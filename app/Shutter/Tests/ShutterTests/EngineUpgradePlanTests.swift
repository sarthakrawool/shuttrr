import XCTest
@testable import Shutter

/// 0.4.1: the launch-time engine check never reinstalls or restarts an engine of the same version and files, never
/// downgrades, and only upgrades to a newer bundled engine.
final class EngineUpgradePlanTests: XCTestCase {
    func testVersionCompare() {
        XCTAssertEqual(EngineUpgrader.compare("0.4.1", "0.4.0"), 1)
        XCTAssertEqual(EngineUpgrader.compare("0.4.0", "0.4.1"), -1)
        XCTAssertEqual(EngineUpgrader.compare("0.4.10", "0.4.9"), 1)
        XCTAssertEqual(EngineUpgrader.compare("v0.4.1\n", "0.4.1"), 0)
        XCTAssertEqual(EngineUpgrader.compare("0.4", "0.4.0"), 0)
        XCTAssertEqual(EngineUpgrader.compare("0.3.2", "0.4.1"), -1)
    }

    func testPlan() {
        var asked = false
        XCTAssertEqual(EngineUpgrader.plan(installed: "0.3.2", bundled: "0.4.1") { asked = true; return false }, .upgrade)
        XCTAssertFalse(asked, "a newer bundled engine needs no file comparison")
        XCTAssertEqual(EngineUpgrader.plan(installed: "0.4.1", bundled: "0.4.1") { true }, .none)
        XCTAssertEqual(EngineUpgrader.plan(installed: "0.4.1", bundled: "0.4.1") { false }, .refreshFiles)
        XCTAssertEqual(EngineUpgrader.plan(installed: "0.4.1", bundled: "0.4.0") { false }, .newerInstalled)
    }

    func testRunningEngineIsOnlyReplacedWhenOlder() {
        XCTAssertTrue(EngineVersionCheck.older(running: "0.4.0", bundled: "0.4.1"))
        XCTAssertFalse(EngineVersionCheck.older(running: "0.4.1", bundled: "0.4.1"))
        XCTAssertFalse(EngineVersionCheck.older(running: "0.4.1", bundled: "0.4.0"))   // a test build never downgrades
        XCTAssertFalse(EngineVersionCheck.older(running: "", bundled: "0.4.1"))
    }

    func testFilesMatchIgnoresCachesAndSeesChanges() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("enginematch-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        let a = root.appendingPathComponent("a"), b = root.appendingPathComponent("b")
        for d in [a, b] {
            try fm.createDirectory(at: d.appendingPathComponent("shutter/__pycache__"), withIntermediateDirectories: true)
            try Data("__version__ = \"0.4.1\"\n".utf8).write(to: d.appendingPathComponent("shutter/__init__.py"))
            try Data("[project]\n".utf8).write(to: d.appendingPathComponent("pyproject.toml"))
        }
        // What bootstrap.sh leaves out of the copy does not count.
        try Data("x".utf8).write(to: a.appendingPathComponent("shutter/__pycache__/m.cpython-311.pyc"))
        try fm.createDirectory(at: a.appendingPathComponent("shutter_engine.egg-info"), withIntermediateDirectories: true)
        try Data("y".utf8).write(to: a.appendingPathComponent("shutter_engine.egg-info/PKG-INFO"))
        XCTAssertTrue(EngineUpgrader.filesMatch(a, b))

        // Same size, other bytes.
        try Data("__version__ = \"0.4.2\"\n".utf8).write(to: b.appendingPathComponent("shutter/__init__.py"))
        XCTAssertFalse(EngineUpgrader.filesMatch(a, b))
        try Data("__version__ = \"0.4.1\"\n".utf8).write(to: b.appendingPathComponent("shutter/__init__.py"))
        XCTAssertTrue(EngineUpgrader.filesMatch(a, b))

        // An extra file.
        try Data("z".utf8).write(to: b.appendingPathComponent("shutter/new.py"))
        XCTAssertFalse(EngineUpgrader.filesMatch(a, b))
    }
}
