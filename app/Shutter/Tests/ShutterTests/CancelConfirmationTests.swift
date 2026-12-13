import XCTest
@testable import Shutter

/// The cancel confirmation (CancelConfirmation.swift). Every cancel the UI can start goes
/// through `EngineStore.cancel`, which uses `CancelFlow`: confirming sends DELETE /v1/jobs/<id>
/// for that one request; dismissing sends nothing and the request keeps running.
final class CancelConfirmationTests: XCTestCase {
    private func makeJob(_ json: String) -> Job {
        try! JSONDecoder().decode(Job.self, from: Data(json.utf8))
    }

    private var runningJob: Job {
        makeJob("""
        {"id":"job-42","state":"running","created_at":100,"progress":0.42,
         "request":{"model":"zimage","prompt":"a watercolour fox in a snowy forest"}}
        """)
    }

    // MARK: Confirm and dismiss

    func testConfirmSendsTheCancelForThatRequest() {
        var asked: [CancelPrompt] = []
        var sent: [String] = []
        let flow = CancelFlow(ask: { asked.append($0); return true }, send: { sent.append($0) })

        XCTAssertTrue(flow.request(CancelPrompt(job: runningJob, modelName: "Z-Image Turbo")))
        XCTAssertEqual(asked.count, 1, "the owner is asked once")
        XCTAssertEqual(sent, ["job-42"], "confirm proceeds to the cancel call for that id")
    }

    func testDismissLeavesTheRequestRunning() {
        var asked: [CancelPrompt] = []
        var sent: [String] = []
        let flow = CancelFlow(ask: { asked.append($0); return false }, send: { sent.append($0) })

        XCTAssertFalse(flow.request(CancelPrompt(job: runningJob, modelName: "Z-Image Turbo")))
        XCTAssertEqual(asked.count, 1, "dismiss still went through the question")
        XCTAssertTrue(sent.isEmpty, "dismiss must not reach the cancel API")
    }

    func testAskComesBeforeAnySend() {
        var events: [String] = []
        let flow = CancelFlow(
            ask: { _ in events.append("ask"); return true },
            send: { events.append("send:\($0)") }
        )
        _ = flow.request(CancelPrompt(job: runningJob))

        XCTAssertEqual(events, ["ask", "send:job-42"], "nothing may be sent before the answer")
    }

    func testEachCancelIsAskedSeparately() {
        var questions = 0
        var sent: [String] = []
        let flow = CancelFlow(ask: { _ in questions += 1; return false }, send: { sent.append($0) })
        let prompt = CancelPrompt(job: runningJob)

        _ = flow.request(prompt)
        _ = flow.request(prompt)

        XCTAssertEqual(questions, 2, "no silent second cancel")
        XCTAssertTrue(sent.isEmpty)
    }

    // MARK: The question names the exact request

    func testPromptIdentifiesTheImageRequest() {
        let prompt = CancelPrompt(job: runningJob, modelName: "Z-Image Turbo")

        XCTAssertEqual(prompt.jobID, "job-42")
        XCTAssertEqual(prompt.modelName, "Z-Image Turbo")
        XCTAssertEqual(prompt.progressPercent, 42)
        XCTAssertEqual(prompt.heading, "Cancel this request?")
        XCTAssertEqual(prompt.keepTitle, "Keep Running")
        XCTAssertEqual(prompt.confirmTitle, "Cancel Request")
        XCTAssertTrue(prompt.message.contains("a watercolour fox in a snowy forest"))
        XCTAssertTrue(prompt.message.contains("Z-Image Turbo"))
        XCTAssertTrue(prompt.message.contains("running at 42%"))
        XCTAssertTrue(prompt.message.contains("job-42"))
        XCTAssertTrue(prompt.message.contains("result is not saved"))
    }

    func testPromptFallsBackToTheRequestIDWithoutAPrompt() {
        let job = makeJob("""
        {"id":"job-99","state":"queued","request":{"model":"wan22","prompt":"   "}}
        """)
        let prompt = CancelPrompt(job: job)

        XCTAssertEqual(prompt.title, "job-99")
        XCTAssertEqual(prompt.modelName, "wan22")
        XCTAssertEqual(prompt.progressPercent, nil)
        XCTAssertTrue(prompt.message.contains("job-99"))
        XCTAssertTrue(prompt.message.contains("queued"))
    }

    func testLongPromptsAreShortenedButStillIdentifyTheRequest() {
        let long = String(repeating: "a very long prompt ", count: 40)
        let job = makeJob("""
        {"id":"job-7","state":"running","progress":0.1,
         "request":{"model":"zimage","prompt":"\(long)"}}
        """)
        let prompt = CancelPrompt(job: job)

        XCTAssertLessThanOrEqual(prompt.title.count, CancelPrompt.titleLimit)
        XCTAssertTrue(prompt.title.hasSuffix("…"))
        XCTAssertTrue(prompt.message.contains("job-7"))
        XCTAssertTrue(prompt.message.contains("zimage"))
        XCTAssertEqual(CancelPrompt.shorten("one two three", limit: 8), "one two…")
    }

    func testVideoAndModelLoadUseTheirOwnWording() {
        let video = makeJob("""
        {"id":"clip-1","state":"running","progress":0.5,
         "request":{"model":"wan22","prompt":"waves at sunset","duration_s":5}}
        """)
        let videoPrompt = CancelPrompt(job: video, modelName: "Wan 2.2")
        XCTAssertEqual(videoPrompt.heading, "Cancel this video?")
        XCTAssertEqual(videoPrompt.confirmTitle, "Cancel Video")

        let load = makeJob("""
        {"id":"load-1","state":"queued","request":{"model":"zimage","params":{"_action":"load"}}}
        """)
        let loadPrompt = CancelPrompt(job: load, modelName: "Z-Image Turbo")
        XCTAssertEqual(loadPrompt.heading, "Cancel this model load?")
        XCTAssertEqual(loadPrompt.confirmTitle, "Cancel Load")
    }
}
