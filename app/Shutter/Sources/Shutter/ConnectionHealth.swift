import Foundation

/// How the app sees the engine right now. Lives in its own Foundation-only file (with the poll
/// rules below) so the rules can be tested without SwiftUI: see ConnectionHealthTests.
enum ConnectionState: Equatable {
    case connecting
    case connected
    /// The engine answered one of the two poll calls, but the other did not finish in time
    /// (usually the request list while a job runs). The last known state stays on screen, actions
    /// stay enabled, and the poll retries at once — the engine is not offline.
    case degraded(String)
    case disconnected(String)

    /// True when the engine answers at least one poll call: requests can be sent.
    var isConnected: Bool {
        switch self {
        case .connected, .degraded: return true
        case .connecting, .disconnected: return false
        }
    }

    var isDegraded: Bool {
        if case .degraded = self { return true }
        return false
    }

    /// Why the connection is not fully healthy; nil while connecting or fully connected.
    var reason: String? {
        switch self {
        case .degraded(let why), .disconnected(let why): return why
        case .connecting, .connected: return nil
        }
    }
}

/// Result of one poll call: the engine answered, or it failed with a sentence for the UI.
enum EndpointOutcome: Equatable {
    case answered
    case failed(String)

    var answered: Bool { self == .answered }
}

/// What one poll of /v1/system and /v1/jobs learned. Before 0.4.4 any failure of either call was
/// treated as "the engine is gone": `system` was dropped, the SSE stream was cancelled and the
/// whole UI went offline while a request could still be running. Now the two calls are judged
/// separately, and a single slow answer only makes the affected part stale.
struct PollOutcome: Equatable {
    var system: EndpointOutcome
    var jobs: EndpointOutcome

    var connection: ConnectionState {
        switch (system, jobs) {
        case (.answered, .answered):
            return .connected
        case (.answered, .failed(let why)):
            return .degraded(why.isEmpty ? "Request list is not updating" : why)
        case (.failed(let why), .answered):
            return .degraded(why.isEmpty ? "Engine status is not updating" : why)
        case (.failed(let sys), .failed(let jobs)):
            return .disconnected(sys.isEmpty ? jobs : sys)
        }
    }

    /// True while either endpoint answers: the engine is up even when one poll call did not finish.
    var isReachable: Bool { system.answered || jobs.answered }

    /// Keep the last memory/models snapshot while the engine answers anything; drop it only when
    /// nothing answers, so an engine that is really gone never shows live-looking numbers.
    var retainsSystem: Bool { isReachable }

    /// The job list is always kept: it is the request history, and the last known state of an
    /// active request is better than a blank page.
    var retainsJobs: Bool { true }

    /// Follow progress events while the engine answers anything; stop only when it is unreachable.
    var cancelsEvents: Bool { !isReachable }

    /// True when the request rows on screen come from an earlier poll (the engine is up, but
    /// /v1/jobs did not answer this time).
    var activityIsStale: Bool { !jobs.answered }
}

/// The poll rules, named so call sites read clearly.
enum ConnectionHealth {
    /// Seconds before the next poll. A reachable engine is retried quickly (its request list may
    /// be stale and progress events may still arrive); an unreachable one backs off 2, 4, 8, 16,
    /// 30 s. Before the first answer ever, every second, so the page appears as soon as it is up.
    static func retryDelay(for outcome: PollOutcome, failures: Int,
                           everConnected: Bool, startTimedOut: Bool) -> Double {
        if outcome.isReachable { return outcome.jobs.answered ? 2 : 1 }
        if !everConnected && !startTimedOut { return 1 }
        return min(30, 2 * pow(2, Double(min(max(failures - 1, 0), 5))))
    }
}
