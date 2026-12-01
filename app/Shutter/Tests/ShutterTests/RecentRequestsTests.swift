import XCTest
@testable import Shutter

final class RecentRequestsTests: XCTestCase {
    private func job(_ id: String, state: String = "done", endedHoursAgo: Double, now: Double) -> Job {
        let ended = now - endedHoursAgo * 3600
        let live = state == "running" || state == "queued"
        let json = #"{"id":"\#(id)","state":"\#(state)","created_at":\#(ended - 60)"#
            + (live ? "}" : #","finished_at":\#(ended)}"#)
        return try! JSONDecoder().decode(Job.self, from: Data(json.utf8))
    }

    func testKeepsLastDayAndAtLeastTwenty() {
        let now = 1_000_000_000.0
        // 5 from today, 30 from last week, newest first (as the list sorts them)
        let today = (0..<5).map { job("t\($0)", endedHoursAgo: Double($0), now: now) }
        let old = (0..<30).map { job("o\($0)", endedHoursAgo: 48 + Double($0), now: now) }
        let shown = QueueView.recent(today + old, now: now)
        XCTAssertEqual(shown.count, 20)            // padded up to the newest 20
        XCTAssertEqual(shown.first?.id, "t0")
        XCTAssertEqual(shown.last?.id, "o14")
    }

    func testAllOfLastDayEvenPastTwenty() {
        let now = 1_000_000_000.0
        let today = (0..<40).map { job("t\($0)", endedHoursAgo: Double($0) * 0.5, now: now) }
        let old = (0..<10).map { job("o\($0)", endedHoursAgo: 30 + Double($0), now: now) }
        XCTAssertEqual(QueueView.recent(today + old, now: now).count, 40)
    }

    func testLiveRequestsAlwaysShow() {
        let now = 1_000_000_000.0
        let live = job("run", state: "running", endedHoursAgo: 100, now: now)
        let old = (0..<30).map { job("o\($0)", endedHoursAgo: 48 + Double($0), now: now) }
        let shown = QueueView.recent([live] + old, now: now)
        XCTAssertEqual(shown.count, 21)
        XCTAssertEqual(shown.first?.id, "run")
    }
}
