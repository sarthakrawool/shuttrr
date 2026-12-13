import XCTest
@testable import Shutter

/// The poll rules behind the engine connection (ConnectionHealth.swift). Before 0.4.4 any failure
/// of either /v1/system or /v1/jobs took the whole app offline: the status was dropped, the SSE
/// stream cancelled and the queue showed a stale list under an "offline" banner while a request
/// could still be running. The rules below judge the two calls separately.
final class ConnectionHealthTests: XCTestCase {
    // MARK: Connection state

    func testBothEndpointsAnswer() {
        let outcome = PollOutcome(system: .answered, jobs: .answered)
        XCTAssertEqual(outcome.connection, .connected)
        XCTAssertTrue(outcome.connection.isConnected)
        XCTAssertNil(outcome.connection.reason)
        XCTAssertTrue(outcome.isReachable)
        XCTAssertFalse(outcome.activityIsStale)
    }

    func testSlowRequestListKeepsTheEngineUp() {
        // The usual case while a job runs: the list (up to 200 rows) misses its 5 s window.
        let outcome = PollOutcome(system: .answered, jobs: .failed("Engine not responding"))
        XCTAssertEqual(outcome.connection, .degraded("Engine not responding"))
        XCTAssertTrue(outcome.connection.isConnected, "requests stay enabled")
        XCTAssertEqual(outcome.connection.reason, "Engine not responding")
        XCTAssertTrue(outcome.isReachable)
        XCTAssertTrue(outcome.activityIsStale, "the rows on screen are from an earlier poll")
        XCTAssertTrue(outcome.retainsSystem, "memory/models keep their last known numbers")
        XCTAssertTrue(outcome.retainsJobs, "the request history is never dropped")
        XCTAssertFalse(outcome.cancelsEvents, "progress events keep updating the rows")
    }

    func testSlowStatusCallKeepsTheEngineUp() {
        let outcome = PollOutcome(system: .failed("Engine not responding"), jobs: .answered)
        XCTAssertEqual(outcome.connection, .degraded("Engine not responding"))
        XCTAssertTrue(outcome.connection.isConnected)
        XCTAssertTrue(outcome.retainsSystem)
        XCTAssertTrue(outcome.retainsJobs)
        XCTAssertFalse(outcome.activityIsStale, "the request list is fresh; only the status is stale")
        XCTAssertFalse(outcome.cancelsEvents)
    }

    func testNothingAnswersMeansDisconnected() {
        let outcome = PollOutcome(system: .failed("Engine not running"), jobs: .failed("Engine not running"))
        XCTAssertEqual(outcome.connection, .disconnected("Engine not running"))
        XCTAssertFalse(outcome.connection.isConnected)
        XCTAssertFalse(outcome.isReachable)
        XCTAssertFalse(outcome.retainsSystem, "stale numbers would look live on a dead engine")
        XCTAssertTrue(outcome.retainsJobs, "the request history stays visible")
        XCTAssertTrue(outcome.cancelsEvents, "no progress events can arrive from a dead engine")
        XCTAssertTrue(outcome.activityIsStale)
    }

    func testEmptyFailureSentencesGetPlainWords() {
        XCTAssertEqual(PollOutcome(system: .answered, jobs: .failed("")).connection,
                       .degraded("Request list is not updating"))
        XCTAssertEqual(PollOutcome(system: .failed(""), jobs: .answered).connection,
                       .degraded("Engine status is not updating"))
        XCTAssertEqual(PollOutcome(system: .failed(""), jobs: .failed("Engine not running")).connection,
                       .disconnected("Engine not running"))
    }

    // MARK: Connection flags

    func testConnectionFlags() {
        XCTAssertFalse(ConnectionState.connected.isDegraded)
        XCTAssertTrue(ConnectionState.degraded("x").isDegraded)
        XCTAssertTrue(ConnectionState.degraded("x").isConnected)
        XCTAssertFalse(ConnectionState.connecting.isConnected)
        XCTAssertFalse(ConnectionState.disconnected("Engine not running").isConnected)
        XCTAssertEqual(ConnectionState.disconnected("Engine not running").reason, "Engine not running")
        XCTAssertNil(ConnectionState.connected.reason)
    }

    // MARK: Poll cadence

    func testRetryDelaysWhileReachable() {
        let fresh = PollOutcome(system: .answered, jobs: .answered)
        let staleList = PollOutcome(system: .answered, jobs: .failed("Engine not responding"))
        XCTAssertEqual(ConnectionHealth.retryDelay(for: fresh, failures: 0, everConnected: true, startTimedOut: false), 2)
        XCTAssertEqual(ConnectionHealth.retryDelay(for: staleList, failures: 0, everConnected: true, startTimedOut: false), 1,
                       "a stale request list is retried at once, not on the slow backoff")
    }

    func testBackoffWhileEngineIsGone() {
        let gone = PollOutcome(system: .failed("Engine not running"), jobs: .failed("Engine not running"))
        XCTAssertEqual(ConnectionHealth.retryDelay(for: gone, failures: 1, everConnected: true, startTimedOut: false), 2)
        XCTAssertEqual(ConnectionHealth.retryDelay(for: gone, failures: 2, everConnected: true, startTimedOut: false), 4)
        XCTAssertEqual(ConnectionHealth.retryDelay(for: gone, failures: 3, everConnected: true, startTimedOut: false), 8)
        XCTAssertEqual(ConnectionHealth.retryDelay(for: gone, failures: 4, everConnected: true, startTimedOut: false), 16)
        XCTAssertEqual(ConnectionHealth.retryDelay(for: gone, failures: 5, everConnected: true, startTimedOut: false), 30)
        XCTAssertEqual(ConnectionHealth.retryDelay(for: gone, failures: 9, everConnected: true, startTimedOut: false), 30)
    }

    func testEverySecondUntilTheEngineFirstAnswers() {
        let gone = PollOutcome(system: .failed("Engine not running"), jobs: .failed("Engine not running"))
        XCTAssertEqual(ConnectionHealth.retryDelay(for: gone, failures: 3, everConnected: false, startTimedOut: false), 1)
        // After the start window gives up, the slow backoff resumes.
        XCTAssertEqual(ConnectionHealth.retryDelay(for: gone, failures: 3, everConnected: false, startTimedOut: true), 8)
    }
}
