import AppKit
import Foundation
import SwiftUI

/// Live view of the engine: polls /v1/system and /v1/jobs every 2 s, follows the SSE
/// stream for smooth progress, and backs off (up to 30 s) while the engine is down.
@MainActor
final class EngineStore: ObservableObject {
    @Published private(set) var connection: ConnectionState = .connecting
    @Published private(set) var system: SystemInfo?
    @Published private(set) var jobs: [Job] = []
    /// True when the request rows on screen come from an earlier poll: the engine answers, but the
    /// request-list call did not finish this time (usually while a job runs). The rows stay shown,
    /// progress events keep them moving, and the header says the list is catching up.
    @Published private(set) var activityStale = false
    @Published private(set) var models: [ModelInfo] = []
    /// Apps that sent requests lately (empty when the engine has no /v1/clients).
    @Published private(set) var clients: [ClientInfo] = []
    private var lastClientsFetch = Date.distantPast
    @Published private(set) var history: [MemoryPoint] = []
    @Published var lastError: String?
    /// When the Requests page was last opened (unix seconds). The red badge on the Requests row counts the failed
    /// requests that finished after it; opening Requests clears the badge.
    static let requestsSeenKey = "requestsSeenAt"
    @Published private(set) var requestsSeenAt: Double = {
        let d = UserDefaults.standard
        if d.object(forKey: EngineStore.requestsSeenKey) == nil {
            d.set(Date().timeIntervalSince1970, forKey: EngineStore.requestsSeenKey)   // older failures don't count
        }
        return d.double(forKey: EngineStore.requestsSeenKey)
    }()

    var unseenFailures: Int {
        jobs.filter { $0.state == .failed && ($0.finishedAt ?? $0.createdAt) > requestsSeenAt }.count
    }

    /// True while the Requests page is on screen: failures that arrive then count as seen at once.
    var requestsOpen = false {
        didSet { if requestsOpen { markRequestsSeen() } }
    }

    func markRequestsSeen() {
        let now = Date().timeIntervalSince1970
        requestsSeenAt = now
        UserDefaults.standard.set(now, forKey: Self.requestsSeenKey)
    }

    /// Called after every successful /v1/system poll (AppDelegate checks the engine version against the app's).
    var onSystem: ((SystemInfo) -> Void)?
    /// Fast / Low memory (GET /v1/settings). Nil until the engine answers; an engine that
    /// has no /v1/settings keeps it nil and the Mode control stays hidden.
    @Published private(set) var settings: EngineSettings?

    /// Models the engine can download (empty when the engine has no /v1/catalog).
    @Published private(set) var catalog: [CatalogModel] = []
    @Published private(set) var catalogRestartNeeded = false
    /// Ids whose Download or Stop button was just pressed (until the engine answers).
    @Published private(set) var catalogPending: Set<String> = []
    private var lastCatalogFetch = Date.distantPast


    private var pollTask: Task<Void, Never>?
    private var eventsTask: Task<Void, Never>?
    private var eventsGeneration = 0
    private var lastEventsStart = Date.distantPast
    private var failures = 0
    private var wakeRequested = false
    private var lastModelsFetch = Date.distantPast
    private let maxHistory = 300 // 10 minutes at 2 s
    private var lastSettingsFetch = Date.distantPast
    /// Every local change gets a number; a reply or event only replaces local state once
    /// the newest change has been answered, so a slow reply cannot pull the thumb back.
    private var settingsSeq = 0
    private var settingsAcked = 0
    private var settingsPostTask: Task<Void, Never>?

    nonisolated init() {}

    // MARK: Derived state

    var runningJob: Job? { jobs.first { $0.state == .running } }
    var waitingJob: Job? { jobs.first { $0.state == .waitingMemory } }
    /// The job the panel should show: running first, then one waiting for memory.
    var currentJob: Job? { runningJob ?? waitingJob }

    var hasActiveJob: Bool {
        jobs.contains { $0.state == .running || $0.state == .waitingMemory || $0.state == .queued }
    }

    var queuePauseSupported: Bool { system?.queue.paused != nil }
    var queuePaused: Bool { system?.queue.paused ?? false }

    var busyProtected: [ProtectedService] {
        (system?.guardInfo.protected ?? []).filter { ($0.busy ?? "").isEmpty == false }
    }

    var installedModels: [ModelInfo] { models.filter { $0.installed } }

    /// True when the only thing to run is the built-in test model: time for the set-up card.
    var needsFirstModel: Bool {
        !catalog.isEmpty && !models.contains { $0.installed && $0.family != "dummy" }
    }
    var catalogDownloading: Bool { catalog.contains { $0.isDownloading } }


    /// SF Symbol for the menu bar: changes while a job runs or memory is refused.
    var menuBarSymbol: String {
        if waitingJob != nil || system?.memory.pressure == "critical" { return "memorychip" }
        if runningJob != nil { return "record.circle" }
        return "camera.aperture"
    }

    // MARK: Lifecycle

    // MARK: Starting (0.2.12): skeleton placeholders until the engine first answers

    /// True until the engine answers for the first time since Shuttrr opened.
    @Published private(set) var everConnected = false
    /// Set when the engine has not answered within `startTimeout` seconds: the normal "cannot reach" page shows.
    @Published private(set) var startTimedOut = false
    /// Seconds since Shuttrr opened, for "Still starting…" (updated every 5 s while starting).
    @Published private(set) var startingFor: Double = 0
    /// Testing: SHUTTER_START_TIMEOUT=<seconds> shortens it.
    static let startTimeout: Double = Double(ProcessInfo.processInfo.environment["SHUTTER_START_TIMEOUT"] ?? "") ?? 90

    /// Skeleton placeholders instead of the page: the engine has not answered yet, has not given up and (when
    /// `engineExited`) did not just exit with an error.
    func isStarting(engineExited: Bool) -> Bool {
        !everConnected && !startTimedOut && !engineExited
    }

    func start() {
        guard pollTask == nil else { return }
        Task { @MainActor [weak self] in
            let t0 = Date()
            while let self, !self.everConnected, !self.startTimedOut {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                self.startingFor = Date().timeIntervalSince(t0)
                if self.startingFor >= Self.startTimeout && !self.everConnected { self.startTimedOut = true }
            }
        }
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let delay = await self?.pollOnce() else { return }
                await self?.waitBeforeNextPoll(seconds: delay)
            }
        }
    }

    func stop() {
        pollTask?.cancel()
        pollTask = nil
        eventsTask?.cancel()
        eventsTask = nil
    }

    /// Re-read the installed models and the catalog now (the Models page opened, or the window came to the front):
    /// a model whose files were deleted disappears, a re-downloaded one shows up.
    func rescanModels() {
        lastModelsFetch = .distantPast
        lastCatalogFetch = .distantPast
        refreshNow()
    }

    /// Poll again right away (after an action, or when the engine was just started).
    func refreshNow() {
        failures = 0
        wakeRequested = true
    }

    private func waitBeforeNextPoll(seconds: Double) async {
        var waited = 0.0
        while waited < seconds && !wakeRequested && !Task.isCancelled {
            try? await Task.sleep(nanoseconds: 250_000_000)
            waited += 0.25
        }
        wakeRequested = false
    }

    /// One poll. Returns how long to wait before the next one.
    ///
    /// /v1/system and /v1/jobs are asked at the same time and judged separately (see ConnectionHealth):
    /// before 0.4.4 they ran one after the other and any failure of either call was treated as "the
    /// engine is gone", which dropped the status and went offline while a request was still running.
    private func pollOnce() async -> Double {
        let api = APIClient.current()
        async let systemFetch = fetchSystem(api)
        async let jobsFetch = fetchJobs(api, limit: 200)
        let sys = await systemFetch
        let list = await jobsFetch
        let outcome = PollOutcome(system: sys.status, jobs: list.status)

        // Connection state first: the toolbar, banners and buttons react to this.
        let wasReachable = connection.isConnected
        let newConnection = outcome.connection
        if newConnection != connection { connection = newConnection }
        if outcome.isReachable && !wasReachable {
            everConnected = true
            lastModelsFetch = .distantPast        // it may be another engine now: ask again
            lastTelemetryFetch = .distantPast
            telemetrySupport = .unknown
        }
        activityStale = outcome.activityIsStale

        // The engine answered its status call: refresh the numbers, the memory graph and everything
        // that hangs off /v1/system.
        if outcome.system.answered, let info = sys.value {
            system = info
            onSystem?(info)
            appendHistory(info.memory)
            failures = 0
            await refreshAroundSystem(api, info)
        } else if !outcome.isReachable {
            // Nothing answered: the last known numbers would look live, so they go.
            system = nil
            failures += 1
        }

        // The engine answered its request list: replace the rows (also the history of older requests,
        // which is why the limit is 200). A failed list keeps the previous rows on screen.
        if outcome.jobs.answered, let rows = list.value {
            jobs = rows.filter { !$0.isModelOperation }
            markCancelling()
            if requestsOpen && unseenFailures > 0 { markRequestsSeen() }
            failures = 0
        }

        if outcome.cancelsEvents {
            eventsTask?.cancel()
            eventsTask = nil
        } else if outcome.isReachable {
            startEventsIfNeeded()
        }

        let delay = ConnectionHealth.retryDelay(for: outcome, failures: failures,
                                                everConnected: everConnected, startTimedOut: startTimedOut)
        // A cancel in flight polls faster (0.3 s) until the engine confirms it.
        return outcome.jobs.answered && !cancelling.isEmpty ? 0.3 : delay
    }

    private func fetchSystem(_ api: APIClient) async -> (value: SystemInfo?, status: EndpointOutcome) {
        do { return (try await api.system(), .answered) }
        catch { return (nil, .failed(Self.describe(error))) }
    }

    private func fetchJobs(_ api: APIClient, limit: Int) async -> (value: [Job]?, status: EndpointOutcome) {
        do { return (try await api.jobs(limit: limit), .answered) }
        catch { return (nil, .failed(Self.describe(error))) }
    }

    /// Everything a fresh /v1/system feeds: models, settings, catalog, clients, telemetry.
    private func refreshAroundSystem(_ api: APIClient, _ sys: SystemInfo) async {
        let modelsEvery: Double = models.contains { $0.isLoading || $0.isWaiting || $0.isInUse }
            || !modelPending.isEmpty || !loadsStarted.isEmpty ? 1.5 : 30
        // the In memory section and the model rows come from the same pool: refetch the rows when it changes,
        // and when a request starts or ends (the row shows "In use" while one runs on it)
        let poolKeys = sys.pool.entries.map(\.key).sorted()
        let running = runningJob?.id ?? ""
        let poolChanged = poolKeys != lastPoolKeys || running != lastRunningID
        lastPoolKeys = poolKeys
        lastRunningID = running
        if poolChanged || Date().timeIntervalSince(lastModelsFetch) > modelsEvery {
            lastModelsFetch = Date()
            if let m = try? await api.models() { setModels(m) }
        }
        if settings == nil || Date().timeIntervalSince(lastSettingsFetch) > 30 {
            lastSettingsFetch = Date()
            let seq = settingsSeq
            if let s = try? await api.settings(), seq == settingsSeq, settingsAcked == settingsSeq {
                settings = s
            }
        } else if let brief = sys.settings {
            applyBrief(brief)
        }
        // Every poll while a download runs (for the progress bar), otherwise now and then.
        let catalogEvery: Double = catalogDownloading ? 1.5 : (needsFirstModel ? 20 : 120)
        if Date().timeIntervalSince(lastCatalogFetch) > catalogEvery {
            lastCatalogFetch = Date()
            if let list = try? await api.catalog() { applyCatalog(list) }
        }
        if Date().timeIntervalSince(lastClientsFetch) > 6 {
            lastClientsFetch = Date()
            clients = (try? await api.clients()) ?? []
        }
        if telemetrySupport != .unsupported,
           Date().timeIntervalSince(lastTelemetryFetch) > (telemetry == nil ? 15 : 300) {
            lastTelemetryFetch = Date()
            await fetchTelemetry(api)
        }
    }

    private func appendHistory(_ m: MemoryInfo) {
        guard m.total > 0 else { return }
        history.append(MemoryPoint(date: Date(),
                                   availableGB: Double(m.available) / Fmt.gib,
                                   swapGB: Double(m.swapUsed) / Fmt.gib))
        if history.count > maxHistory {
            history.removeFirst(history.count - maxHistory)
        }
    }

    private static func describe(_ error: Error) -> String {
        if let u = error as? URLError {
            switch u.code {
            case .cannotConnectToHost, .networkConnectionLost, .cannotFindHost:
                return "Engine not running"
            case .timedOut:
                return "Engine not responding"
            default:
                break
            }
        }
        return error.localizedDescription
    }

    // MARK: Events (SSE)

    private func startEventsIfNeeded() {
        // At most one attempt every 10 s, so a missing /v1/events is not hammered.
        guard eventsTask == nil, Date().timeIntervalSince(lastEventsStart) > 10 else { return }
        lastEventsStart = Date()
        eventsGeneration += 1
        let generation = eventsGeneration
        eventsTask = Task { [weak self] in
            await self?.followEvents()
            // Stream ended: allow the next successful poll to reconnect, unless a newer
            // stream has already replaced this one.
            guard let self, self.eventsGeneration == generation else { return }
            self.eventsTask = nil
        }
    }

    private func followEvents() async {
        guard let url = try? APIClient.current().eventsURL() else { return }
        var req = URLRequest(url: url)
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        do {
            let (bytes, response) = try await APIClient.streamSession.bytes(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { return }
            for try await line in bytes.lines {
                if Task.isCancelled { return }
                guard line.hasPrefix("data:") else { continue }
                let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
                guard let data = payload.data(using: .utf8),
                      let event = try? JSONDecoder().decode(EngineEvent.self, from: data) else { continue }
                handle(event)
            }
        } catch {
            // Dropped stream; polling carries on and restarts it.
        }
    }

    private func handle(_ event: EngineEvent) {
        if event.kind == "job.progress", let id = event.jobId,
           let i = jobs.firstIndex(where: { $0.id == id }) {
            if let p = event.data["progress"]?.doubleValue { jobs[i].progress = p }
            if let s = event.data["stage"]?.stringValue { jobs[i].stage = s }
            if let e = event.data["eta_s"]?.doubleValue { jobs[i].etaS = e }
            if jobs[i].state.isLive { jobs[i].stateRaw = JobState.running.rawValue }
        } else if event.kind == "settings.changed" {
            if let mode = event.data["mode"]?.stringValue, let eff = event.data["efficiency"]?.doubleValue {
                applyBrief(mode: mode, efficiency: eff)
            }
        } else if event.kind.hasPrefix("job.") || event.kind.hasPrefix("model.") {
            wakeRequested = true
        }
    }

    // MARK: Modes (docs/MODES.md)

    private func applyBrief(_ b: SettingsBrief) { applyBrief(mode: b.mode, efficiency: b.efficiency) }

    /// Follow a change made elsewhere (dashboard, CLI), unless a local change is in flight.
    private func applyBrief(mode: String, efficiency: Double) {
        guard var s = settings, settingsAcked == settingsSeq else { return }
        guard s.mode != mode || abs(s.efficiency - efficiency) > 1e-6 else { return }
        s.mode = mode
        s.efficiency = efficiency
        s.rung = s.rungID(mode: mode, efficiency: efficiency)
        settings = s
    }

    func setMode(_ mode: String) {
        guard var s = settings, s.mode != mode else { return }
        s.mode = mode
        s.rung = s.rungID(mode: mode, efficiency: s.efficiency)
        settings = s
        postSettings(after: 0)
    }

    /// Set the efficiency (0...1). `commit` sends now (release / key press); otherwise the
    /// POST waits for 250 ms of quiet so a drag sends one request, not dozens.
    func setEfficiency(_ value: Double, commit: Bool = true) {
        guard var s = settings else { return }
        let v = (min(1, max(0, value)) * 10_000).rounded() / 10_000
        s.efficiency = v
        s.rung = s.rungID(mode: s.mode, efficiency: v)
        settings = s
        postSettings(after: commit ? 0 : 0.25)
    }

    /// Send the current mode and efficiency (both, so a debounce cancelled by a newer
    /// change never drops a value).
    private func postSettings(after delay: Double) {
        settingsSeq += 1
        let seq = settingsSeq
        settingsPostTask?.cancel()
        settingsPostTask = Task { [weak self] in
            if delay > 0 {
                try? await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
                if Task.isCancelled { return }
            }
            guard let self, let current = self.settings else { return }
            do {
                let s = try await APIClient.current().updateSettings(mode: current.mode, efficiency: current.efficiency)
                if seq == self.settingsSeq { self.settings = s }
                self.settingsAcked = max(self.settingsAcked, seq)
            } catch {
                self.settingsAcked = max(self.settingsAcked, seq)
                if seq == self.settingsSeq {
                    self.lastError = error.localizedDescription
                    self.lastSettingsFetch = .distantPast // fetch the engine's values again
                    self.wakeRequested = true
                }
            }
        }
    }

    /// "Fast" / "Low memory · Lower memory" for a job row; nil when the job carries no mode.
    func modeText(for job: Job) -> String? {
        guard let info = job.modeInfo else { return nil }
        if info.mode == "adaptive" || info.rung == "adaptive" { return "Adaptive" }
        if info.mode == "fast" {
            if let r = info.rung, let s = settings, r != s.ladder.first?.id {
                return "Fast · \(s.label(forRung: r))"
            }
            return "Fast"
        }
        var rungID = info.rung
        if rungID == nil, let s = settings, let e = info.efficiency {
            rungID = s.rungID(mode: "low_memory", efficiency: e)
        }
        guard let r = rungID else { return "Low memory" }
        return "Low memory · \(settings?.label(forRung: r) ?? r)"
    }

    /// The most recent finished Fast job that stepped down to fit, if any.
    var lastSteppedDown: (job: Job, rung: String)? {
        let done = jobs.filter { $0.state == .done && $0.finishedAt != nil }
            .sorted { ($0.finishedAt ?? 0) > ($1.finishedAt ?? 0) }
        guard let last = done.first, let info = last.modeInfo, info.mode == "fast",
              info.steppedDownFrom != nil, let r = info.rung else { return nil }
        return (last, r)
    }

    // MARK: Actions

    func submit(_ request: NewJobRequest) async -> Bool {
        do {
            _ = try await APIClient.current().submit(request)
            refreshNow()
            return true
        } catch {
            lastError = error.localizedDescription
            return false
        }
    }

    /// Requests whose Cancel was pressed and that have not stopped yet. They show "Cancelling…" at once (the button
    /// turns into a spinner) and the store polls every 0.3 s until the engine confirms, instead of every 2 s.
    @Published private(set) var cancelling: Set<String> = []

    func isCancelling(_ job: Job) -> Bool { cancelling.contains(job.id) || job.cancelRequested }

    /// Every cancel asks first. The question names the exact request; Keep Running leaves it
    /// going, and only Cancel Request reaches `sendCancel`, the app's one DELETE /v1/jobs call.
    private lazy var cancelFlow = CancelFlow(
        ask: { CancelPromptAlert.confirm($0) },
        send: { [weak self] id in self?.sendCancel(id: id) }
    )

    func cancel(_ job: Job) {
        guard !cancelling.contains(job.id), !job.state.isTerminal else { return }
        let name = models.first { $0.id == job.request.model }?.displayName
        cancelFlow.request(CancelPrompt(job: job, modelName: name))
    }

    /// Sends the cancel that the owner confirmed. Only `cancel(_:)` (through `cancelFlow`)
    /// calls this; no view talks to the cancel endpoint on its own.
    private func sendCancel(id: String) {
        guard !cancelling.contains(id), !(jobs.first { $0.id == id }?.state.isTerminal ?? false) else { return }
        cancelling.insert(id)
        markCancelling()
        Task {
            do {
                _ = try await APIClient.current().cancel(id: id)
            } catch {
                cancelling.remove(id)
                markCancelling()
                lastError = error.localizedDescription
            }
            refreshNow()
        }
    }

    /// True while a request-history delete is being sent (buttons wait for the answer).
    @Published private(set) var historyDeleting = false

    /// Every history delete asks first. The question names the entries; Keep History leaves
    /// them alone, and only Clear History / Delete Selected reaches `sendHistoryDelete`, the
    /// app's one DELETE /v1/jobs/history call.
    private lazy var historyDeleteFlow = HistoryDeleteFlow(
        ask: { HistoryDeleteAlert.confirm($0) },
        send: { [weak self] prompt in self?.sendHistoryDelete(prompt) }
    )

    /// "Clear History…": removes every finished request from the history, after confirmation.
    /// Returns true only when the owner confirmed and the delete was sent.
    @discardableResult
    func clearRequestHistory() -> Bool {
        guard !historyDeleting else { return false }
        let finished = jobs.filter { $0.state.isTerminal && !$0.isModelOperation }
        guard !finished.isEmpty else { return false }
        return historyDeleteFlow.request(HistoryDeletePrompt(allFinished: finished))
    }

    /// "Delete Selected…": removes only the chosen finished requests, after confirmation.
    /// Live requests and unknown ids are left out of the prompt. Returns true only when the
    /// owner confirmed and the delete was sent.
    @discardableResult
    func deleteRequestHistory(_ ids: [String]) -> Bool {
        guard !historyDeleting else { return false }
        let wanted = Set(ids)
        let chosen = jobs.filter { wanted.contains($0.id) && $0.state.isTerminal && !$0.isModelOperation }
        guard !chosen.isEmpty else { return false }
        return historyDeleteFlow.request(HistoryDeletePrompt(selected: chosen))
    }

    /// Sends the history delete that the owner confirmed. Only `clearRequestHistory` /
    /// `deleteRequestHistory` (through `historyDeleteFlow`) call this; no view talks to the
    /// history endpoint on its own.
    private func sendHistoryDelete(_ prompt: HistoryDeletePrompt) {
        guard !historyDeleting else { return }
        let all = prompt.allFinished
        let ids = prompt.requestIDs
        historyDeleting = true
        Task {
            do {
                let result = try await APIClient.current().deleteRequestHistory(all: all, ids: ids)
                let removed = Set(result.deleted)
                if !removed.isEmpty {
                    jobs.removeAll { removed.contains($0.id) }
                    cancelling = cancelling.subtracting(removed)
                }
            } catch APIError.http(404, _) {
                lastError = "Update the engine to delete request history."
            } catch APIError.http(let code, let message) {
                lastError = message.isEmpty
                    ? "Could not delete request history (HTTP \(code))."
                    : "Could not delete request history: \(message)"
            } catch {
                lastError = error.localizedDescription
            }
            historyDeleting = false
            refreshNow()
        }
    }

    @Published private(set) var forceStopping = false

    /// Ends every waiting and running request, also ones stuck on Cancelling…
    func forceStopAll() {
        guard !forceStopping else { return }
        forceStopping = true
        Task {
            do {
                try await APIClient.current().forceStopAll()
                cancelling = []
            } catch APIError.http(404, _) {
                lastError = "Update the engine to use Force Stop All."
            } catch {
                lastError = error.localizedDescription
            }
            forceStopping = false
            refreshNow()
        }
    }

    /// Shows Cancelling… on the rows whose Cancel was pressed; forgets requests that have stopped.
    private func markCancelling() {
        guard !cancelling.isEmpty else { return }
        let live = Set(jobs.filter { $0.state.isLive }.map(\.id))
        cancelling = cancelling.filter { live.contains($0) }
        for i in jobs.indices where cancelling.contains(jobs[i].id) && jobs[i].state == .running {
            jobs[i].cancelRequested = true
        }
    }

    /// Model ids whose Load / Unload / Cancel was just pressed (until the engine answers).
    @Published private(set) var modelPending: Set<String> = []

    /// The red popup in the main window (memory short, or a load that failed).
    @Published var loadFailure: LoadFailure?
    /// Models this app asked to load: a failure reported for them opens the popup.
    private var loadsStarted: Set<String> = []
    private var lastPoolKeys: [String] = []
    private var lastRunningID = ""

    func loadModel(_ id: String, wait: Bool = false) {
        loadFailure = nil
        modelAction(id) { [weak self] api in
            if let refusal = try await api.loadModel(id: id, wait: wait) {
                let name = self?.models.first { $0.id == id }?.displayName ?? refusal.modelName
                self?.loadFailure = LoadFailure.memory(refusal, name: refusal.modelName.isEmpty ? name : refusal.modelName)
            } else {
                self?.loadsStarted.insert(id)
            }
        }
    }

    func unloadModel(_ id: String) {
        loadsStarted.remove(id)
        modelAction(id) { try await $0.unloadModel(id: id) }
    }

    /// Opens the popup for a load this app started that the engine reports as failed.
    private func noticeLoadFailures(_ list: [ModelInfo]) {
        for m in list where loadsStarted.contains(m.id) && !m.loadError.isEmpty {
            loadsStarted.remove(m.id)
            loadFailure = LoadFailure.other(modelID: m.id, name: m.displayName, reason: m.loadError)
        }
        for m in list where m.isLoaded { loadsStarted.remove(m.id) }
    }

    private func setModels(_ list: [ModelInfo]) {
        // The engine's built-in test model ("dummy") is never offered in the app: only models the person downloads.
        models = list.filter { $0.family != "dummy" }
        noticeLoadFailures(list)
    }

    private func modelAction(_ id: String, _ call: @escaping (APIClient) async throws -> Void) {
        guard !modelPending.contains(id) else { return }
        modelPending.insert(id)
        Task {
            let api = APIClient.current()
            do {
                try await call(api)
                lastError = nil
            } catch {
                lastError = error.localizedDescription
            }
            if let m = try? await api.models() { setModels(m) }
            lastModelsFetch = Date()
            modelPending.remove(id)
            refreshNow()
        }
    }

    /// Unload one component, or every unpinned one when `key` is nil.
    func release(key: String?) {
        Task {
            let api = APIClient.current()
            do {
                _ = try await api.releasePool(key: key)
            } catch {
                lastError = error.localizedDescription
            }
            // refresh the model rows at once, so their Load / Unload button matches the In memory section
            if let m = try? await api.models() { setModels(m) }
            lastModelsFetch = Date()
            refreshNow()
        }
    }

    func setQueuePaused(_ paused: Bool) {
        Task {
            do {
                try await APIClient.current().setQueuePaused(paused)
            } catch {
                lastError = error.localizedDescription
            }
            refreshNow()
        }
    }

    // MARK: Model downloads

    private func applyCatalog(_ list: CatalogList) {
        let wasDownloading = catalogDownloading
        catalog = list.models
        catalogRestartNeeded = list.restartNeeded
        if wasDownloading && !catalogDownloading {
            lastModelsFetch = .distantPast     // a download just ended: the new model shows up
            lastSettingsFetch = .distantPast
            refreshNow()
        }
    }

    /// The model whose licence the person is asked to accept before its download (shows LicenceSheet).
    @Published var licenceAsk: CatalogModel?

    func startDownload(_ id: String) {
        if let m = catalog.first(where: { $0.id == id }), m.needsLicence {
            licenceAsk = m
            return
        }
        catalogAction(id) { try await $0.startDownload(id: id) }
    }

    /// "I agree" in LicenceSheet: accepted in the engine's config with the download request.
    func acceptLicenceAndDownload(_ id: String) {
        licenceAsk = nil
        catalogAction(id) { try await $0.startDownload(id: id, acceptLicence: true) }
    }
    func stopDownload(_ id: String) { catalogAction(id) { try await $0.stopDownload(id: id) } }

    /// MiniMax-H3-Image's picture decoder: saved by the engine, which downloads it if it is not here yet; the
    /// Models list then shows that download.
    func setVAE(_ id: String, _ vae: String) async throws -> RequestOptions {
        let o = try await APIClient.current().setVAE(model: id, vae: vae)
        lastCatalogFetch = .distantPast
        refreshNow()
        return o
    }

    private func catalogAction(_ id: String, _ call: @escaping (APIClient) async throws -> CatalogList) {
        guard !catalogPending.contains(id) else { return }
        catalogPending.insert(id)
        Task {
            do {
                applyCatalog(try await call(APIClient.current()))
            } catch {
                lastError = error.localizedDescription
            }
            catalogPending.remove(id)
            lastCatalogFetch = Date()
            refreshNow()
        }
    }

    // MARK: Help The Dev Improve (opt-in, anonymous usage and crash reports; the engine sends them)

    enum TelemetrySupport: Sendable { case unknown, supported, unsupported }

    /// Nil until the engine answers GET /v1/telemetry, and on engines without it (the feature then stays hidden).
    @Published private(set) var telemetry: TelemetryInfo?
    @Published private(set) var telemetrySupport: TelemetrySupport = .unknown
    @Published private(set) var telemetryBusy = false
    private var lastTelemetryFetch = Date.distantPast
    /// The one-time question was answered or closed in this session (it never comes back, even if saving failed).
    @Published private(set) var telemetryAskClosed = false
    /// A choice made during set-up while the engine was not answering yet: "on" or "off", sent when it answers.
    static let telemetryPendingKey = "telemetryPendingChoice"

    /// The one-time question for people who already finished set-up before this feature existed.
    var shouldAskTelemetry: Bool {
        telemetrySupport == .supported && telemetry?.asked == false && !telemetryAskClosed
            && UserDefaults.standard.bool(forKey: SetupRunner.onboardingDoneKey)
            && UserDefaults.standard.string(forKey: Self.telemetryPendingKey) == nil
    }

    nonisolated static func isUnsupported(_ error: Error) -> Bool {
        if case APIError.http(let code, _) = error { return [404, 405, 501].contains(code) }
        return false
    }

    func refreshTelemetry() {
        Task { await fetchTelemetry(APIClient.current()) }
    }

    private func fetchTelemetry(_ api: APIClient) async {
        do {
            var t = try await api.telemetry()
            telemetrySupport = .supported
            if let pending = UserDefaults.standard.string(forKey: Self.telemetryPendingKey) {
                if !t.asked, let sent = try? await api.setTelemetry(enabled: pending == "on") { t = sent }
                UserDefaults.standard.removeObject(forKey: Self.telemetryPendingKey)
            }
            telemetry = t
        } catch {
            if Self.isUnsupported(error) {
                telemetrySupport = .unsupported
                telemetry = nil
            }
        }
    }

    /// Switch "Help The Dev Improve" on or off. `keepIfUnreachable` (set-up): when the engine does not answer yet,
    /// the choice is kept and sent once it does. Returns false when it could not be saved.
    @discardableResult
    func setTelemetry(_ on: Bool, keepIfUnreachable: Bool = false) async -> Bool {
        telemetryBusy = true
        defer { telemetryBusy = false }
        if var t = telemetry { t.enabled = on; t.asked = true; telemetry = t }
        do {
            telemetry = try await APIClient.current().setTelemetry(enabled: on)
            telemetrySupport = .supported
            UserDefaults.standard.removeObject(forKey: Self.telemetryPendingKey)
            return true
        } catch {
            if Self.isUnsupported(error) {
                telemetrySupport = .unsupported
                telemetry = nil
                UserDefaults.standard.removeObject(forKey: Self.telemetryPendingKey)
            } else if keepIfUnreachable {
                UserDefaults.standard.set(on ? "on" : "off", forKey: Self.telemetryPendingKey)
            } else {
                lastError = error.localizedDescription
                lastTelemetryFetch = .distantPast         // read the engine's value again
                refreshNow()
            }
            return false
        }
    }

    /// The one-time question was answered (`on` given) or closed (`on` nil): it never shows again.
    func closeTelemetryAsk(_ on: Bool?) {
        telemetryAskClosed = true
        Task {
            if let on {
                await setTelemetry(on)
            } else if let t = try? await APIClient.current().markTelemetryAsked() {
                telemetry = t
            }
        }
    }

    func reloadModels() {
        Task {
            do {
                setModels(try await APIClient.current().models())
                lastModelsFetch = Date()
            } catch {
                lastError = error.localizedDescription
            }
        }
    }
}
