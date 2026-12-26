import AppKit
import SwiftUI

/// Queue: title + actions, the blocking banner (only when something blocks), the memory bar,
/// then the jobs table (job, model + memory mode, status + progress, time, peak memory, cancel).
struct QueueView: View {
    @EnvironmentObject private var store: EngineStore

    let query: String
    let filter: QueueFilter
    @ViewBinding var selectedJob: Job.ID?
    let onNewJob: () -> Void
    let onShowAll: () -> Void

    /// Testing: SHUTTER_TEST_OLDER=1 opens the page with older requests shown.
    @ViewState private var showOlder = ProcessInfo.processInfo.environment["SHUTTER_TEST_OLDER"] == "1"

    @ViewState private var confirmForceStop = false
    /// Choose finished requests to delete from the history (live ones cannot be selected).
    @ViewState private var selecting = false
    @ViewState private var selectedHistory: Set<String> = []

    /// Finished requests stay in the list for this long...
    static let recentWindow: Double = 24 * 60 * 60
    /// ...and the list never shows fewer finished ones than this (if there are that many).
    static let recentMinimum = 20

    init(query: String, filter: QueueFilter, selectedJob: Binding<Job.ID?>,
         onNewJob: @escaping () -> Void, onShowAll: @escaping () -> Void) {
        self.query = query
        self.filter = filter
        self._selectedJob = selectedJob
        self.onNewJob = onNewJob
        self.onShowAll = onShowAll
    }

    static func matches(_ job: Job, _ query: String) -> Bool {
        let q = query.trimmingCharacters(in: .whitespaces).lowercased()
        guard !q.isEmpty else { return true }
        return [job.id, job.request.model, job.request.prompt, job.stateRaw, job.message]
            .joined(separator: " ").lowercased().contains(q)
    }

    /// Running first, then waiting, then queued (priority, then oldest), then finished (newest).
    private var sortedJobs: [Job] {
        func rank(_ s: JobState) -> Int {
            switch s {
            case .running: return 0
            case .waitingMemory: return 1
            case .queued: return 2
            default: return 3
            }
        }
        return store.jobs.sorted { a, b in
            let ra = rank(a.state), rb = rank(b.state)
            if ra != rb { return ra < rb }
            if ra < 3 {
                if a.request.priority != b.request.priority { return a.request.priority > b.request.priority }
                return a.createdAt < b.createdAt
            }
            return (a.finishedAt ?? a.createdAt) > (b.finishedAt ?? b.createdAt)
        }
    }

    private var matchingJobs: [Job] {
        sortedJobs.filter { filter.includes($0.state) && QueueView.matches($0, query) }
    }

    private var searching: Bool { !query.trimmingCharacters(in: .whitespaces).isEmpty }

    /// Live requests always show. Finished ones show if they ended in the last 24 h, and never fewer than
    /// the newest 20. A search always looks through everything.
    static func recent(_ jobs: [Job], now: Double = Date().timeIntervalSince1970) -> [Job] {
        var finishedShown = 0
        return jobs.filter { job in
            if job.state.isLive { return true }
            let ended = job.finishedAt ?? job.createdAt
            if finishedShown < recentMinimum || ended >= now - recentWindow {
                finishedShown += 1
                return true
            }
            return false
        }
    }

    private var recentJobs: [Job] { QueueView.recent(matchingJobs) }

    private var visibleJobs: [Job] {
        (searching || showOlder) ? matchingJobs : recentJobs
    }

    /// How many finished requests the recent view leaves out (0 while searching).
    private var olderCount: Int { searching ? 0 : matchingJobs.count - recentJobs.count }

    var body: some View {
        ScrollViewReader { proxy in
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.Space.s5) {
                HStack(alignment: .center, spacing: Theme.Space.s4) {
                    PageTitle(title: "Requests", subtitle: subtitle)
                    Spacer()
                    if selecting {
                        let count = selectedHistory.count
                        Button(count == 0 ? "Delete Selected…" : "Delete Selected (\(count))…") {
                            if store.deleteRequestHistory(Array(selectedHistory)) {
                                selectedHistory.removeAll()
                                selecting = false
                            }
                        }
                        .buttonStyle(.kit(.line))
                        .help("Delete the selected finished requests and their generated files (asks first)")
                        .disabled(count == 0 || !store.connection.isConnected || store.historyDeleting)
                        Button("Done") {
                            selecting = false
                            selectedHistory.removeAll()
                        }
                        .buttonStyle(.kit(.line))
                        .help("Leave selection without deleting anything")
                    } else {
                        if store.queuePauseSupported {
                            Button(store.queuePaused ? "Resume" : "Pause") {
                                store.setQueuePaused(!store.queuePaused)
                            }
                            .buttonStyle(.kit(.line))
                            .disabled(!store.connection.isConnected)
                        }
                        if store.jobs.contains(where: { $0.state.isLive }) {
                            Button("Force Stop All Requests") { confirmForceStop = true }
                                .buttonStyle(.kit(.line))
                                .help("End every waiting and running request now, also stuck ones")
                                .disabled(!store.connection.isConnected || store.forceStopping)
                        }
                        if finishedCount > 0 {
                            Button("Select") { selecting = true }
                                .buttonStyle(.kit(.line))
                                .help("Choose finished requests to delete from the history")
                                .disabled(!store.connection.isConnected || store.historyDeleting)
                            Button("Clear History…") { store.clearRequestHistory() }
                                .buttonStyle(.kit(.line))
                                .help("Clear all finished requests and their generated files (asks first); live requests and model files stay")
                                .disabled(!store.connection.isConnected || store.historyDeleting)
                        }
                    }
                    Button("New Request", action: onNewJob)
                        .buttonStyle(.kit(.ink))
                        .disabled(!store.connection.isConnected)
                }

                BlockingBanner()

                if let sys = store.system {
                    MemoryBar(parts: MemoryParts(sys))
                }

                jobsTable
            }
            .padding(.horizontal, Theme.Space.s6)
            .padding(.top, Theme.Space.s5)
            .padding(.bottom, Theme.Space.s6)
        }
        .sheet(isPresented: $confirmForceStop) {
            ConfirmSheet(title: "Force stop all requests?",
                         message: "Every waiting and running request ends now, from every app, and none of them starts again. If one is stuck, the engine restarts to end it.",
                         confirmTitle: "Force Stop All", destructive: true,
                         onCancel: { confirmForceStop = false },
                         onConfirm: { confirmForceStop = false; store.forceStopAll() })
        }
        // Keep the selection to rows that still exist; leave selection when nothing finished remains.
        .onChange(of: store.jobs.map(\.id)) { _, ids in
            selectedHistory.formIntersection(Set(ids))
            if selecting && !store.jobs.contains(where: { $0.state.isTerminal }) {
                selectedHistory.removeAll()
                selecting = false
            }
        }
        // Testing: SHUTTER_TEST_SCROLL=bottom shows the end of the list (for screenshots).
        .defaultScrollAnchor(ProcessInfo.processInfo.environment["SHUTTER_TEST_SCROLL"] == "bottom" ? .bottom : .top)
        // Testing: SHUTTER_TEST_SELECT=<id> also scrolls that request into view.
        .task(id: visibleJobs.count) {
            guard let id = ProcessInfo.processInfo.environment["SHUTTER_TEST_SELECT"],
                  visibleJobs.contains(where: { $0.id == id }) else { return }
            proxy.scrollTo(id, anchor: .center)
        }
        }
    }

    private var finishedCount: Int {
        store.jobs.filter { $0.state.isTerminal }.count
    }

    private var subtitle: String {
        guard let q = store.system?.queue else { return "" }
        var parts: [String] = []
        if q.running > 0 { parts.append("\(q.running) running") }
        if q.waitingMemory > 0 { parts.append("\(q.waitingMemory) waiting for memory") }
        if q.queued > 0 { parts.append("\(q.queued) queued") }
        parts.append("\(q.done) done")
        if q.failed > 0 { parts.append("\(q.failed) failed") }
        return parts.joined(separator: " · ")
    }

    @ViewBuilder
    private var jobsTable: some View {
        if store.jobs.isEmpty {
            if store.connection.isConnected {
                EmptyStateView(title: "No requests yet",
                               message: "Requests arrive from ComfyUI and other apps through the API. Press ⌘N to send one from here.") {
                    Button("New Request", action: onNewJob).buttonStyle(.kit(.ink))
                }
            }
        } else if visibleJobs.isEmpty {
            EmptyStateView(title: "No matching requests",
                           message: query.isEmpty ? "No \(filter.rawValue) requests right now." : "Nothing matches “\(query)”. Press esc in the search field to clear it.") {
                Button("Show All", action: onShowAll).buttonStyle(.kit(.line))
            }
        } else {
            VStack(spacing: 0) {
                QueueHeaderRow()
                ForEach(visibleJobs) { job in
                    JobRow(job: job,
                           selected: selectedJob == job.id || (selecting && selectedHistory.contains(job.id)),
                           historySelecting: selecting,
                           historyChecked: selectedHistory.contains(job.id)) {
                        store.cancel(job)
                    }
                    .onTapGesture {
                        if selecting {
                            guard job.state.isTerminal else { return }
                            if selectedHistory.contains(job.id) {
                                selectedHistory.remove(job.id)
                            } else {
                                selectedHistory.insert(job.id)
                            }
                        } else {
                            selectedJob = (selectedJob == job.id) ? nil : job.id
                        }
                    }
                    .contextMenu {
                        JobMenu(job: job,
                                onCancel: { store.cancel(job) },
                                onDelete: { store.deleteRequestHistory([job.id]) })
                    }
                    if !selecting && selectedJob == job.id && job.hasPrompt {
                        PromptDetail(job: job)
                    }
                }
            }
            olderToggle
        }
    }
}

extension QueueView {
    /// "Show 53 Older Requests" under the recent list, "Show Only Recent" once they are shown.
    @ViewBuilder
    fileprivate var olderToggle: some View {
        if olderCount > 0 {
            HStack(spacing: Theme.Space.s3) {
                Button(showOlder ? "Show Only Recent" : (olderCount == 1 ? "Show 1 Older Request" : "Show \(olderCount) Older Requests")) {
                    showOlder.toggle()
                }
                .buttonStyle(.kit(.line, small: true))
                Text(showOlder ? "Showing all \(matchingJobs.count) requests." : "Finished more than a day ago.")
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
                    .lineLimit(1)
                Spacer(minLength: 0)
            }
            .padding(.top, Theme.Space.s1)
        }
    }
}

// MARK: - Columns (header and rows share these widths)

private extension View {
    func column(_ width: CGFloat?, _ alignment: Alignment = .leading) -> some View {
        Group {
            if let width {
                self.frame(width: width, alignment: alignment)
            } else {
                self.frame(maxWidth: .infinity, alignment: alignment)
            }
        }
        .padding(.horizontal, Theme.Space.s3)
    }
}

private struct QueueHeaderRow: View {
    /// Wide enough for "Z-Image Turbo" over "Fast · Lowest memory" without cutting either.
    static let modelColumn: CGFloat = 176

    var body: some View {
        HStack(spacing: 0) {
            Text("Request").column(nil)
            Text("Model").column(Self.modelColumn)
            Text("Status").column(Theme.Metric.colStatus)
            Text("Time").column(Theme.Metric.colTime, .trailing)
            Text("Peak").column(Theme.Metric.colPeak, .trailing)
            Color.clear.frame(height: 1).column(Theme.Metric.colAction)
        }
        .font(Theme.Fonts.metaMedium)
        .foregroundStyle(Theme.Palette.muted)
        .frame(height: Theme.Metric.tableHeaderHeight)
        .overlay(alignment: .bottom) { Hairline() }
        .accessibilityHidden(true)
    }
}

private struct JobRow: View {
    @EnvironmentObject private var store: EngineStore
    let job: Job
    let selected: Bool
    var historySelecting = false
    var historyChecked = false
    let onCancel: () -> Void

    var body: some View {
        HStack(spacing: 0) {
            HStack(spacing: Theme.Space.s2) {
                if historySelecting {
                    Image(systemName: historyChecked ? "checkmark.circle.fill"
                          : (job.state.isTerminal ? "circle" : "circle.dashed"))
                        .font(.system(size: Theme.Size.row))
                        .foregroundStyle(historyChecked ? Theme.Palette.onAccent
                                         : Theme.rowMeta(selected: selected))
                        .opacity(job.state.isTerminal ? 1 : 0.4)
                        .accessibilityHidden(true)
                }
                VStack(alignment: .leading, spacing: 0) {
                    Text(middleTruncated(job.displayTitle, max: 90))
                        .font(job.hasPrompt ? Theme.Fonts.rowMedium : Theme.Fonts.mono)
                        .foregroundStyle(Theme.rowTitle(selected: selected))
                        .help(job.hasPrompt ? job.request.prompt : "")
                    Text(job.detailLine)
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.rowMeta(selected: selected))
                        .help(job.message)
                }
                .lineLimit(1)
                .truncationMode(.tail)
            }
            .column(nil)

            VStack(alignment: .leading, spacing: 0) {
                Text(store.models.first { $0.id == job.request.model }?.displayName ?? job.request.model)
                    .font(Theme.Fonts.row)
                    .foregroundStyle(Theme.rowTitle(selected: selected))
                Text(store.modeText(for: job) ?? job.request.kindLabel)
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.rowMeta(selected: selected))
            }
            .lineLimit(1)
            .truncationMode(.middle)
            .column(QueueHeaderRow.modelColumn)

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: Theme.Space.s2) {
                    StateBadge(job: job)
                    if job.state == .running || (job.state.isLive && job.progress > 0) {
                        ProgressLine(value: job.progress,
                                     tint: selected ? Theme.Palette.onAccent : Theme.Palette.ink,
                                     track: selected ? Theme.Palette.onAccent.opacity(0.3) : Theme.Palette.fill)
                        Text(Fmt.percent(job.progress))
                            .font(Theme.Fonts.meta)
                            .monospacedDigit()
                            .foregroundStyle(Theme.rowMeta(selected: selected))
                    }
                }
                // "About 3 min left" / "Estimating…" / "About 2 min once it starts" (0.2.11)
                if job.state.isLive && !store.isCancelling(job), let t = job.timeLeftText {
                    Text(t)
                        .font(Theme.Fonts.meta)
                        .monospacedDigit()
                        .lineLimit(1)
                        .foregroundStyle(Theme.rowMeta(selected: selected))
                }
            }
            .column(Theme.Metric.colStatus)

            Group {
                if job.state.isLive {
                    TimelineView(.periodic(from: .now, by: 1)) { _ in clockText }
                } else {
                    clockText
                }
            }
            .column(Theme.Metric.colTime, .trailing)

            Text(Fmt.gb(job.peakBytes))
                .font(Theme.Fonts.row)
                .monospacedDigit()
                .foregroundStyle(job.peakBytes == nil ? Theme.rowMeta(selected: selected) : (selected ? Theme.Palette.onAccent : Theme.Palette.ink2))
                .column(Theme.Metric.colPeak, .trailing)

            Group {
                if job.state.isLive && store.isCancelling(job) {
                    HStack(spacing: Theme.Space.s1) {
                        ProgressView().controlSize(.mini)
                        Text("Cancelling…")
                            .font(Theme.Fonts.meta)
                            .lineLimit(1)
                            .fixedSize()
                            .foregroundStyle(Theme.rowMeta(selected: selected))
                    }
                    .help("Stopping at the next safe point, usually within a couple of seconds")
                } else if job.state.isLive {
                    Button("Cancel", action: onCancel)
                        .buttonStyle(.kit(.line, small: true))
                        .help("Cancel this request (asks first)")
                } else if job.state == .done && !job.audioOutputs.isEmpty {
                    PlayButton(files: job.audioOutputs)
                } else if job.state == .done && !job.imageOutputs.isEmpty {
                    ImageThumbButton(files: job.imageOutputs)
                } else if job.state == .done && !job.videoOutputs.isEmpty {
                    VideoThumbButton(files: job.videoOutputs, sound: job.videoHasSound)
                } else {
                    Color.clear.frame(height: 1)
                }
            }
            .column(Theme.Metric.colAction, .trailing)
        }
        .frame(height: Theme.Metric.rowHeight)
        .background(selected ? Theme.Palette.accent : Color.clear)
        .overlay(alignment: .bottom) { Hairline() }
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private var clockText: some View {
        let c = job.clockSeconds
        return Text(Clock.format(c.seconds))
            .font(Theme.Fonts.row)
            .monospacedDigit()
            .foregroundStyle(c.waiting ? Theme.rowMeta(selected: selected) : (selected ? Theme.Palette.onAccent : Theme.Palette.ink2))
    }
}

/// Right-click menu on a job row.
private struct JobMenu: View {
    let job: Job
    let onCancel: () -> Void
    var onDelete: () -> Void = {}

    var body: some View {
        if job.imageOutputs.count > 1 {
            Button("Open Pictures") {
                for f in job.imageOutputs { NSWorkspace.shared.open(URL(fileURLWithPath: f)) }
            }
        }
        if let clip = job.videoOutputs.first {
            Button(job.videoHasSound ? "Play Clip (with Sound)" : "Play Clip") {
                NSWorkspace.shared.open(URL(fileURLWithPath: clip))
            }
        }
        if let path = job.outputPath {
            Button("View in Finder") {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
            }
        }
        if job.hasPrompt {
            Button("Copy Prompt") { copyToPasteboard(job.request.prompt) }
        }
        Button("Copy Request ID") {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(job.id, forType: .string)
        }
        if !job.message.isEmpty {
            Button("Copy Message") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(job.message, forType: .string)
            }
        }
        if job.state.isLive {
            Divider()
            Button("Cancel Request…", action: onCancel)
        } else if job.state.isTerminal {
            Divider()
            Button("Delete from History…", action: onDelete)
                .help("Delete this request and its generated files from the history (asks first)")
        }
    }
}

private func copyToPasteboard(_ text: String) {
    NSPasteboard.general.clearContents()
    NSPasteboard.general.setString(text, forType: .string)
}

/// Opens under the selected row: the whole prompt (selectable), the negative prompt if any,
/// the seed, and a Copy Prompt button.
private struct PromptDetail: View {
    let job: Job

    /// The seed the request ran with: params override the request's default.
    private var seed: Int {
        if case .number(let n)? = job.request.params["seed"] { return Int(n) }
        return job.request.seed
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s2) {
            Text(job.request.prompt)
                .font(Theme.Fonts.row)
                .foregroundStyle(Theme.Palette.ink)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            let negative = job.request.negativePrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            if !negative.isEmpty {
                (Text("Negative: ").foregroundStyle(Theme.Palette.muted) + Text(negative).foregroundStyle(Theme.Palette.ink2))
                    .font(Theme.Fonts.meta)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            HStack(spacing: Theme.Space.s3) {
                Text("Seed \(seed)")
                    .font(Theme.Fonts.meta)
                    .monospacedDigit()
                    .foregroundStyle(Theme.Palette.muted)
                    .textSelection(.enabled)
                Spacer(minLength: 0)
                Button("Copy Prompt") { copyToPasteboard(job.request.prompt) }
                    .buttonStyle(.kit(.line, small: true))
            }
        }
        .padding(.horizontal, Theme.Space.s3)
        .padding(.vertical, Theme.Space.s3)
        .background(Theme.Palette.fill.opacity(0.5))
        .overlay(alignment: .bottom) { Hairline() }
    }
}
