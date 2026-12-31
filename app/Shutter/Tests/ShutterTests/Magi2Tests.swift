import XCTest
@testable import Shutter

/// MAGI-2 preview (video with sound, always 10 s): request options, the draft the sheet sends, video results.
final class Magi2Tests: XCTestCase {
    private let optionsJSON = #"""
    {"model":"magi2-preview","kind":"video","editable":true,"audio":true,"fixed_frames":125,"clip_seconds":10.0,
     "memory_step":false,
     "defaults":{"width":256,"height":448,"frames":125,"fps":12.5,"steps":40,"guidance":5.0,"audio_guidance":7.0,"shift":7.0},
     "mac_defaults":{"width":256,"height":448,"frames":125,"fps":12.5,"steps":40,"guidance":5.0,"audio_guidance":7.0,"shift":7.0},
     "user_defaults":{},"sizes":[{"width":256,"height":448,"label":"256x448 (portrait, fastest)"}],
     "limits":{"min_side":128,"frames_rule":"fixed"},
     "estimate":{"seconds":1300,"label":"About 22 min on this Mac (estimate)","peak_bytes":9000000000,
                 "fit":{"level":"barely"},"warnings":["Clips are always 10 seconds, with sound."],"issues":[]}}
    """#

    func testOptionsDecode() throws {
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(optionsJSON.utf8))
        XCTAssertTrue(o.audio)
        XCTAssertEqual(o.fixedFrames, 125)
        XCTAssertEqual(o.clipSeconds, 10)
        XCTAssertFalse(o.memoryStep)
        XCTAssertEqual(o.defaults.audioGuidance, 7)
    }

    func testDraftKeepsFramesFixedAndSendsSoundGuidance() throws {
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(optionsJSON.utf8))
        var d = RequestDraft(o.defaults, options: o)
        d.frames = "33"           // never shown for this model; the fixed count wins
        d.audioGuidance = "6.5"
        let v = d.values
        XCTAssertEqual(v.frames, 125)
        XCTAssertEqual(v.audioGuidance, 6.5)
        XCTAssertNil(v.vaeTile)
        XCTAssertNil(d.problem)
        d.audioGuidance = "x"
        XCTAssertNotNil(d.problem)
        let body = String(data: try JSONEncoder().encode(RequestDraft(o.defaults, options: o).values), encoding: .utf8)!
        XCTAssertTrue(body.contains("\"audio_guidance\":7"))
        XCTAssertFalse(body.contains("vae_tile"))
    }

    /// Full MAGI-2 (local-only Beta): editable frames and duration, no fixed length, no sound guidance field,
    /// no memory step, and a default draft that still carries tiled decode (ignored by the adapter).
    func testFullOptionsEditableFrames() throws {
        let json = #"""
        {"model":"magi2-mxfp4","kind":"video","editable":true,"audio":true,"memory_step":false,
         "defaults":{"width":640,"height":352,"frames":65,"fps":12.5,"steps":16,"guidance":1.0,
                     "resident_layers":0,"dense_bits":8,"decoder":"turbo","moe_token_chunk":4096,"mhc_token_chunk":4096},
         "mac_defaults":{"width":640,"height":352,"frames":65,"fps":12.5,"steps":16,"guidance":1.0},
         "user_defaults":{},
         "sizes":[{"width":640,"height":352,"label":"640x352 (360p 16:9, default, fastest)"}],
         "limits":{"min_side":128,"max_side":1472,"size_multiple":16,"frames_min":5,"frames_max":185,
                   "frames_rule":"4n+1","steps_min":1,"steps_max":100,"guidance_min":1.0,"guidance_max":1.0,
                   "max_area":0}}
        """#
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(json.utf8))
        XCTAssertTrue(o.audio)
        XCTAssertFalse(o.memoryStep)
        XCTAssertNil(o.fixedFrames)
        XCTAssertNil(o.clipSeconds)
        XCTAssertEqual(o.defaults.width, 640)
        XCTAssertEqual(o.defaults.height, 352)
        XCTAssertEqual(o.defaults.frames, 65)
        XCTAssertEqual(o.defaults.fps, 12.5)
        XCTAssertEqual(o.defaults.steps, 16)
        XCTAssertEqual(o.defaults.guidance, 1)
        XCTAssertNil(o.defaults.audioGuidance)

        var d = RequestDraft(o.defaults, options: o)
        XCTAssertNil(d.problem)
        XCTAssertEqual(d.duration, "5.12")
        XCTAssertEqual(d.values.frames, 65)
        XCTAssertEqual(d.values.vaeTile, true)
        XCTAssertEqual(d.values.summary,
                       "640x352 · 65 frames · 16 steps · guidance 1 · tiled decode on")
        d.frames = "129"
        XCTAssertEqual(d.values.frames, 129)
        d.syncDuration()
        XCTAssertEqual(d.duration, "10.24")
    }

    func testWanOptionsUnchanged() throws {
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(#"{"model":"wan","editable":true,"defaults":{"frames":25}}"#.utf8))
        XCTAssertNil(o.fixedFrames)
        XCTAssertTrue(o.memoryStep)
        XCTAssertFalse(o.audio)
        let v = RequestDraft(o.defaults, options: o).values
        XCTAssertEqual(v.frames, 25)
        XCTAssertNil(v.audioGuidance)
        XCTAssertEqual(v.vaeTile, true)
    }

    func testVideoResult() throws {
        let j = try JSONDecoder().decode(Job.self, from: Data(#"{"id":"m","state":"done","result":{"output":"/o/m.mp4","kind":"video","audio":true}}"#.utf8))
        XCTAssertEqual(j.videoOutputs, ["/o/m.mp4"])
        XCTAssertTrue(j.videoHasSound)
        XCTAssertTrue(j.audioOutputs.isEmpty)
        let w = try JSONDecoder().decode(Job.self, from: Data(#"{"id":"w","state":"done","result":{"output":"/o/w.mp4"}}"#.utf8))
        XCTAssertFalse(w.videoHasSound)
    }

    func testModelInfoAudio() throws {
        let m = try JSONDecoder().decode(ModelInfo.self, from: Data(#"{"id":"magi2-preview","kind":"video","audio":true}"#.utf8))
        XCTAssertTrue(m.audio)
    }
}
