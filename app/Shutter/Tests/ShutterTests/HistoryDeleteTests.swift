import XCTest
@testable import Shutter

/// The history delete confirmation (HistoryDelete.swift). Every delete the UI can start
/// goes through `EngineStore.clearRequestHistory` / `EngineStore.deleteRequestHistory`,
/// which use `HistoryDeleteFlow`: confirming sends DELETE /v1/jobs/history for that scope
/// ({"all": true} or {"ids": [...]}); dismissing sends nothing and the history stays.
final class HistoryDeleteTests: XCTestCase {
    private func makeJob(_ json: String) -> Job {
        try! JSONDecoder().decode(Job.self, from: Data(json.utf8))
    }

    private func doneJob(_ id: String, prompt: String, output: String? = nil, outputs: [String] = []) -> Job {
        var result = ""
        if let output {
            result = #", "result": {"output": "\#(output)"}"#
        } else if !outputs.isEmpty {
            let list = outputs.map { "\"\($0)\"" }.joined(separator: ",")
            result = #", "result": {"output": "\#(outputs[0])", "outputs": [\#(list)]}"#
        }
        return makeJob("""
        {"id":"\(id)","state":"done","created_at":100\(result),
         "request":{"model":"zimage","prompt":"\(prompt)"}}
        """)
    }

    private var liveJob: Job {
        makeJob("""
        {"id":"job-live","state":"running","created_at":100,"progress":0.4,
         "request":{"model":"zimage","prompt":"a watercolour fox in a snowy forest"}}
        """)
    }

    private var failedJob: Job {
        makeJob("""
        {"id":"job-9","state":"failed","created_at":95,
         "request":{"model":"zimage","prompt":"a lighthouse at dusk"}}
        """)
    }

    // MARK: Confirm and dismiss

    func testConfirmSendsClearAllForEveryFinishedRequest() {
        var asked: [HistoryDeletePrompt] = []
        var sent: [HistoryDeletePrompt] = []
        let flow = HistoryDeleteFlow(ask: { asked.append($0); return true }, send: { sent.append($0) })
        let prompt = HistoryDeletePrompt(allFinished: [doneJob("job-1", prompt: "fox"), failedJob, liveJob])

        XCTAssertTrue(flow.request(prompt))
        XCTAssertEqual(asked, [prompt], "the owner is asked once, with the finished scope")
        XCTAssertEqual(sent, [prompt])
        XCTAssertTrue(sent[0].allFinished)
        XCTAssertTrue(sent[0].requestIDs.isEmpty)
        XCTAssertEqual(sent[0].count, 2)
    }

    func testConfirmSendsOnlyTheSelectedFinishedRequests() {
        var sent: [HistoryDeletePrompt] = []
        let flow = HistoryDeleteFlow(ask: { _ in true }, send: { sent.append($0) })
        let selected = [doneJob("job-1", prompt: "one"), failedJob, doneJob("job-2", prompt: "two"), liveJob]
        let prompt = HistoryDeletePrompt(selected: selected)

        XCTAssertTrue(flow.request(prompt))
        XCTAssertEqual(sent.count, 1)
        XCTAssertFalse(sent[0].allFinished)
        XCTAssertEqual(sent[0].requestIDs, ["job-1", "job-9", "job-2"], "live requests are not part of the delete")
        XCTAssertEqual(sent[0].count, 3)
    }

    func testDismissLeavesTheHistoryUntouched() {
        var asked = 0
        var sent: [HistoryDeletePrompt] = []
        let flow = HistoryDeleteFlow(ask: { _ in asked += 1; return false }, send: { sent.append($0) })
        let prompt = HistoryDeletePrompt(allFinished: [doneJob("job-1", prompt: "fox")])

        XCTAssertFalse(flow.request(prompt))
        XCTAssertEqual(asked, 1, "dismiss still went through the question")
        XCTAssertTrue(sent.isEmpty, "dismiss must not reach the history-delete API")
    }

    func testAskComesBeforeAnySend() {
        var events: [String] = []
        let flow = HistoryDeleteFlow(
            ask: { _ in events.append("ask"); return true },
            send: { _ in events.append("send") }
        )
        _ = flow.request(HistoryDeletePrompt(selected: [doneJob("job-1", prompt: "fox")]))

        XCTAssertEqual(events, ["ask", "send"], "nothing may be sent before the answer")
    }

    func testEachDeleteIsAskedSeparately() {
        var questions = 0
        var sent = 0
        let flow = HistoryDeleteFlow(ask: { _ in questions += 1; return false }, send: { _ in sent += 1 })
        let prompt = HistoryDeletePrompt(selected: [doneJob("job-1", prompt: "fox")])

        _ = flow.request(prompt)
        _ = flow.request(prompt)

        XCTAssertEqual(questions, 2, "no silent second delete")
        XCTAssertEqual(sent, 0)
    }

    func testEmptySelectionNeverAsksOrSends() {
        var asked = 0
        var sent = 0
        let flow = HistoryDeleteFlow(ask: { _ in asked += 1; return true }, send: { _ in sent += 1 })

        XCTAssertFalse(flow.request(HistoryDeletePrompt(selected: [liveJob])))
        XCTAssertFalse(flow.request(HistoryDeletePrompt(allFinished: [liveJob])))
        XCTAssertEqual(asked, 0, "there is nothing to confirm")
        XCTAssertEqual(sent, 0)
    }

    // MARK: The question names the scope

    func testClearAllPromptWording() {
        let prompt = HistoryDeletePrompt(allFinished: [doneJob("job-1", prompt: "fox"), failedJob, liveJob, doneJob("job-2", prompt: "two")])

        XCTAssertEqual(prompt.count, 3, "running requests are not counted")
        XCTAssertEqual(prompt.heading, "Clear request history?")
        XCTAssertEqual(prompt.cancelTitle, "Keep History")
        XCTAssertEqual(prompt.confirmTitle, "Clear History")
        XCTAssertTrue(prompt.message.contains("all 3 finished requests"))
        XCTAssertTrue(prompt.message.contains("not touched"))
        XCTAssertTrue(prompt.message.contains("Model files are never deleted"))
        XCTAssertTrue(prompt.files.isEmpty)
        XCTAssertTrue(prompt.message.contains("No generated output files are recorded"))
    }

    // MARK: Generated output files named in the confirmation

    func testPromptNamesEveryGeneratedFileForSelectedRequests() {
        let prompt = HistoryDeletePrompt(selected: [
            doneJob("job-1", prompt: "one", output: "/Users/me/Pictures/fox.png"),
            doneJob("job-2", prompt: "two", outputs: ["/Users/me/Pictures/two-a.png", "/Users/me/Pictures/two-b.png"]),
        ])

        XCTAssertEqual(prompt.files, ["/Users/me/Pictures/fox.png", "/Users/me/Pictures/two-a.png", "/Users/me/Pictures/two-b.png"])
        XCTAssertTrue(prompt.message.contains("these 3 generated files"))
        XCTAssertTrue(prompt.message.contains("/Users/me/Pictures/fox.png"))
        XCTAssertTrue(prompt.message.contains("/Users/me/Pictures/two-a.png"))
        XCTAssertTrue(prompt.message.contains("/Users/me/Pictures/two-b.png"))
        XCTAssertTrue(prompt.message.contains("already missing are skipped"))
        XCTAssertTrue(prompt.message.contains("Model files are never deleted"))
    }

    func testClearAllNamesTheGeneratedFilesAndDeduplicatesThem() {
        let prompt = HistoryDeletePrompt(allFinished: [
            doneJob("job-1", prompt: "one", output: "/tmp/shared.png"),
            doneJob("job-2", prompt: "two", output: "/tmp/shared.png"),
            doneJob("job-3", prompt: "three", output: "/tmp/other.png"),
            liveJob,
        ])

        XCTAssertEqual(prompt.files, ["/tmp/shared.png", "/tmp/other.png"])
        XCTAssertTrue(prompt.message.contains("these 2 generated files"))
        XCTAssertTrue(prompt.message.contains("/tmp/shared.png"))
        XCTAssertTrue(prompt.message.contains("/tmp/other.png"))
    }

    func testOneGeneratedFileUsesSingularWording() {
        let prompt = HistoryDeletePrompt(selected: [doneJob("job-1", prompt: "one", output: "/tmp/only.png")])

        XCTAssertTrue(prompt.message.contains("this generated file from this Mac"))
        XCTAssertTrue(prompt.message.contains("/tmp/only.png"))
        XCTAssertFalse(prompt.message.contains("these generated files"))
    }

    func testEveryGeneratedFileIsNamed() {
        let jobs = (1...7).map { doneJob("job-\($0)", prompt: "p\($0)", output: "/tmp/file-\($0).png") }
        let prompt = HistoryDeletePrompt(selected: jobs)

        XCTAssertEqual(prompt.files.count, 7)
        for path in prompt.files {
            XCTAssertTrue(prompt.message.contains(path), "confirmation must name \(path)")
        }
    }

    func testFailedRequestDoesNotOfferRequestOutputUnlessProduced() {
        let job = makeJob("""
        {"id":"job-f","state":"failed","result":{},
         "request":{"model":"zimage","prompt":"failed","output":"/tmp/pre-existing.png"}}
        """)
        let prompt = HistoryDeletePrompt(selected: [job])

        XCTAssertTrue(prompt.files.isEmpty, "request.output alone is not a generated file for a failed request")
        XCTAssertTrue(prompt.message.contains("for this request."))
    }

    func testDoneRequestFallsBackToItsOutputWhenResultHasNoPath() {
        let job = makeJob("""
        {"id":"job-d","state":"done","result":{},
         "request":{"model":"zimage","prompt":"done","output":"/tmp/fallback.png"}}
        """)
        let prompt = HistoryDeletePrompt(selected: [job])

        XCTAssertEqual(prompt.files, ["/tmp/fallback.png"])
    }

    func testClearOneRequestUsesSingularWording() {
        let prompt = HistoryDeletePrompt(allFinished: [doneJob("job-1", prompt: "fox")])

        XCTAssertTrue(prompt.message.contains("1 finished request"))
        XCTAssertEqual(prompt.heading, "Clear request history?")
    }

    func testSelectedPromptNamesTheRequestsAndTheirIDs() {
        let prompt = HistoryDeletePrompt(selected: [doneJob("job-1", prompt: "a fox in snow"), failedJob])

        XCTAssertEqual(prompt.heading, "Delete these 2 requests from history?")
        XCTAssertEqual(prompt.confirmTitle, "Delete 2 Requests")
        XCTAssertTrue(prompt.message.contains("a fox in snow"))
        XCTAssertTrue(prompt.message.contains("request job-1"))
        XCTAssertTrue(prompt.message.contains("a lighthouse at dusk"))
        XCTAssertTrue(prompt.message.contains("request job-9"))
        XCTAssertTrue(prompt.message.contains("not touched"))
        XCTAssertTrue(prompt.message.contains("Model files are never deleted"))
    }

    func testOneSelectedRequestUsesSingularWording() {
        let prompt = HistoryDeletePrompt(selected: [doneJob("job-1", prompt: "a fox in snow")])

        XCTAssertEqual(prompt.heading, "Delete this request from history?")
        XCTAssertEqual(prompt.confirmTitle, "Delete Request")
        XCTAssertEqual(prompt.cancelTitle, "Keep History")
    }

    func testSelectedPromptListsAtMostThreeThenCountsTheRest() {
        let jobs = (1...5).map { doneJob("job-\($0)", prompt: "picture \($0)") }
        let prompt = HistoryDeletePrompt(selected: jobs)

        XCTAssertEqual(prompt.count, 5)
        XCTAssertEqual(prompt.requestIDs, jobs.map(\.id))
        XCTAssertTrue(prompt.message.contains("picture 1") && prompt.message.contains("picture 3"))
        XCTAssertFalse(prompt.message.contains("picture 4"), "only the first three are listed")
        XCTAssertTrue(prompt.message.contains("and 2 more"))
    }

    func testPromptFallsBackToTheRequestIDWithoutAPrompt() {
        let job = makeJob("""
        {"id":"job-99","state":"cancelled","request":{"model":"zimage","prompt":"   "}}
        """)
        let prompt = HistoryDeletePrompt(selected: [job])

        XCTAssertEqual(prompt.names, ["request job-99"])
        XCTAssertTrue(prompt.message.contains("request job-99"))
    }

    func testLongPromptsAreShortenedOnAWordBoundary() {
        let long = String(repeating: "a very long prompt ", count: 40)
        let prompt = HistoryDeletePrompt(selected: [doneJob("job-7", prompt: long)])

        XCTAssertEqual(prompt.names.count, 1)
        XCTAssertLessThanOrEqual(prompt.names[0].count, HistoryDeletePrompt.titleLimit + "” · request job-7".count + 1)
        XCTAssertTrue(prompt.names[0].hasSuffix("…” · request job-7"))
        XCTAssertEqual(HistoryDeletePrompt.shorten("one two three", limit: 8), "one two…")
    }

    func testModelLoadsAreNotRequestHistory() {
        let load = makeJob("""
        {"id":"load-1","state":"done","request":{"model":"zimage","params":{"_action":"load"}}}
        """)
        let prompt = HistoryDeletePrompt(allFinished: [load, doneJob("job-1", prompt: "fox")])

        XCTAssertEqual(prompt.count, 1)
        let selected = HistoryDeletePrompt(selected: [load])
        XCTAssertEqual(selected.count, 0)
        XCTAssertTrue(selected.requestIDs.isEmpty)
    }

    // MARK: Wire shapes

    func testDeleteResultDecodesDeletedSkippedAndFiles() {
        let json = """
        {"deleted":["job-1"],"skipped":[{"id":"job-2","reason":"not_finished"},{"id":"job-3","reason":"not_found"}],
         "deleted_files":["/tmp/a.png"],"missing_files":["/tmp/gone.png"],"skipped_files":["/models/keep.bin"]}
        """
        let r = try! JSONDecoder().decode(HistoryDeleteResult.self, from: Data(json.utf8))
        XCTAssertEqual(r.deleted, ["job-1"])
        XCTAssertEqual(r.skipped.map(\.id), ["job-2", "job-3"])
        XCTAssertEqual(r.skipped.map(\.reason), ["not_finished", "not_found"])
        XCTAssertEqual(r.filesDeleted, ["/tmp/a.png"])
        XCTAssertEqual(r.filesMissing, ["/tmp/gone.png"])
        XCTAssertEqual(r.filesSkipped, ["/models/keep.bin"])

        let empty = try! JSONDecoder().decode(HistoryDeleteResult.self, from: Data("{}".utf8))
        XCTAssertTrue(empty.deleted.isEmpty && empty.skipped.isEmpty && empty.filesDeleted.isEmpty)
    }
}
