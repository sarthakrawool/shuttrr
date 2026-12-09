import Foundation

/// What the owner is shown before a request is cancelled. Built from the job itself, so the
/// question names the exact image/clip (prompt, model and request id) instead of a generic
/// "cancel?" that could belong to any row.
struct CancelPrompt: Equatable, Sendable {
    /// How much of a long prompt is shown in the question.
    static let titleLimit = 160

    let jobID: String
    let title: String
    let modelName: String
    let stateLabel: String
    let progressPercent: Int?
    let isVideo: Bool
    let isModelLoad: Bool

    init(job: Job, modelName: String? = nil) {
        let prompt = job.request.prompt
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\n", with: " ")
        jobID = job.id
        title = Self.shorten(prompt.isEmpty ? job.id : prompt)
        let name = (modelName ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !name.isEmpty {
            self.modelName = name
        } else {
            self.modelName = job.request.model.isEmpty ? "unknown model" : job.request.model
        }
        stateLabel = job.state.label
        if job.state == .running {
            progressPercent = Int((min(max(job.progress, 0), 1) * 100).rounded())
        } else {
            progressPercent = nil
        }
        isVideo = job.request.durationS != nil
        isModelLoad = job.isModelOperation
    }

    /// The question's title. A model load is named as such; every generation is a request,
    /// whether it makes a picture or a clip.
    var heading: String {
        if isModelLoad { return "Cancel this model load?" }
        if isVideo { return "Cancel this video?" }
        return "Cancel this request?"
    }

    /// The whole question: the prompt (or request id), what it is running on, its state and the
    /// request id. The last line says what confirming does.
    var message: String {
        var status = stateLabel.lowercased()
        if let percent = progressPercent { status += " at \(percent)%" }
        return "“\(title)”\n\(modelName) · \(status) · request \(jobID)\n\n"
            + "Stopping it now means its result is not saved."
    }

    /// The safe choice, and the default button (Return keeps the request running).
    var keepTitle: String { "Keep Running" }

    /// The destructive choice, only after a deliberate click.
    var confirmTitle: String {
        if isModelLoad { return "Cancel Load" }
        if isVideo { return "Cancel Video" }
        return "Cancel Request"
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

/// The gate every cancel goes through: ask first, send only on a yes. `EngineStore.cancel`
/// uses this, and it is the only code path that calls `DELETE /v1/jobs/<id>`.
struct CancelFlow {
    typealias Ask = (CancelPrompt) -> Bool
    typealias Send = (String) -> Void

    let ask: Ask
    let send: Send

    init(ask: @escaping Ask, send: @escaping Send) {
        self.ask = ask
        self.send = send
    }

    /// Returns true only when the owner confirmed and the cancel was sent. Dismissing the
    /// question leaves the request untouched.
    @discardableResult
    func request(_ prompt: CancelPrompt) -> Bool {
        guard ask(prompt) else { return false }
        send(prompt.jobID)
        return true
    }
}
