import Foundation

/// What the owner is shown before request history is deleted. Built from the entries being
/// removed, so the question names exactly what goes (requests and their generated output
/// files), and says what stays: live requests, model files and inputs.
struct HistoryDeletePrompt: Equatable, Sendable {
    enum Scope: Equatable, Sendable {
        case allFinished
        case selected(ids: [String])
    }

    /// How many entries are being removed.
    let count: Int
    /// The entries named in the question, one line each (the first few, then "and N more").
    let names: [String]
    /// Generated output files that will be removed from the Mac, one entry per file.
    let files: [String]
    let scope: Scope

    /// Everything finished in the request list: the scope of "Clear History".
    init(allFinished jobs: [Job]) {
        let finished = jobs.filter { $0.state.isTerminal && !$0.isModelOperation }
        count = finished.count
        names = []
        files = Self.uniqueFiles(in: finished)
        scope = .allFinished
    }

    /// Only the chosen finished requests: the scope of "Delete Selected".
    init(selected jobs: [Job]) {
        let chosen = jobs.filter { $0.state.isTerminal && !$0.isModelOperation }
        count = chosen.count
        names = chosen.map(Self.name)
        files = Self.uniqueFiles(in: chosen)
        scope = .selected(ids: chosen.map(\.id))
    }

    /// Output files of the chosen requests, in order and without duplicates.
    static func uniqueFiles(in jobs: [Job]) -> [String] {
        var seen: Set<String> = []
        var out: [String] = []
        for job in jobs {
            for path in job.generatedOutputPaths where seen.insert(path).inserted {
                out.append(path)
            }
        }
        return out
    }

    /// Request ids sent to DELETE /v1/jobs/history (empty for "all finished").
    var requestIDs: [String] {
        if case .selected(let ids) = scope { return ids }
        return []
    }

    /// True for "all finished" (`{"all": true}`), false for a selected list (`{"ids": [...]}`).
    var allFinished: Bool {
        if case .allFinished = scope { return true }
        return false
    }

    /// The question's title.
    var heading: String {
        switch scope {
        case .allFinished:
            return "Clear request history?"
        case .selected:
            if count == 1 { return "Delete this request from history?" }
            if count > 1 { return "Delete these \(count) requests from history?" }
            return "Delete selected requests from history?"
        }
    }

    /// The whole question: which entries go, what stays, and what confirming does.
    var message: String {
        var lines: [String] = []
        if count == 0 {
            lines.append("There are no finished requests to delete.")
        } else if allFinished {
            lines.append(count == 1
                ? "This removes 1 finished request from the history."
                : "This removes all \(count) finished requests from the history.")
        } else {
            let shown = names.prefix(Self.nameLimit)
            lines.append(contentsOf: shown.map { "• \($0)" })
            let rest = names.count - shown.count
            if rest > 0 {
                lines.append(rest == 1 ? "and 1 more" : "and \(rest) more")
            }
        }
        lines.append("")
        if files.isEmpty {
            lines.append(count == 1
                ? "No generated output files are recorded for this request."
                : "No generated output files are recorded for these requests.")
        } else {
            lines.append(files.count == 1
                ? "This also deletes this generated file from this Mac:"
                : "This also deletes these \(files.count) generated files from this Mac:")
            lines.append(contentsOf: files.map { "• \($0)" })
            lines.append("Files that are already missing are skipped.")
        }
        lines.append("")
        lines.append("Running, waiting and queued requests are not touched. Model files are never deleted.")
        return lines.joined(separator: "\n")
    }

    /// The safe choice, and the default button (Return keeps the history).
    var cancelTitle: String { "Keep History" }

    /// The destructive choice, only after a deliberate click.
    var confirmTitle: String {
        if allFinished { return "Clear History" }
        if count == 1 { return "Delete Request" }
        if count > 1 { return "Delete \(count) Requests" }
        return "Delete Selected"
    }

    static let nameLimit = 3
    static let titleLimit = 80

    /// One request line: the prompt (shortened) and its request id so the owner can tell
    /// which entry goes. Falls back to the request id when the prompt is empty.
    static func name(_ job: Job) -> String {
        let prompt = job.request.prompt
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\n", with: " ")
        guard !prompt.isEmpty else { return "request \(job.id)" }
        return "“\(shorten(prompt))” · request \(job.id)"
    }

    /// Long prompts are shortened on a word boundary when that keeps most of the text.
    static func shorten(_ text: String, limit: Int = titleLimit) -> String {
        guard text.count > limit else { return text }
        let cut = text.prefix(limit - 1)
        if let space = cut.lastIndex(of: " "),
           cut.distance(from: cut.startIndex, to: space) >= (limit - 1) * 3 / 5 {
            return String(cut[..<space]) + "…"
        }
        return cut.trimmingCharacters(in: .whitespaces) + "…"
    }
}

/// The gate every history delete goes through: ask first, send only on a yes.
/// `EngineStore.clearRequestHistory` / `EngineStore.deleteRequestHistory` use this, and
/// `EngineStore.sendHistoryDelete` is the only code path that calls `DELETE /v1/jobs/history`.
struct HistoryDeleteFlow {
    typealias Ask = (HistoryDeletePrompt) -> Bool
    typealias Send = (HistoryDeletePrompt) -> Void

    let ask: Ask
    let send: Send

    init(ask: @escaping Ask, send: @escaping Send) {
        self.ask = ask
        self.send = send
    }

    /// Returns true only when the owner confirmed and the delete was sent. Dismissing the
    /// question leaves the history untouched, and an empty prompt never asks or sends.
    @discardableResult
    func request(_ prompt: HistoryDeletePrompt) -> Bool {
        guard prompt.count > 0 else { return false }
        guard ask(prompt) else { return false }
        send(prompt)
        return true
    }
}
