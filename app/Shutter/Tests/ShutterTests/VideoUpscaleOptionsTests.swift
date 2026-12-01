import XCTest
@testable import Shutter

final class VideoUpscaleOptionsTests: XCTestCase {
    func testRequestOptionsReadTheClipUpscalerChoices() throws {
        let json = #"""
        {"model":"kandinsky-vsr-2.0","kind":"video","editable":false,"video_upscale":true,
         "factors":[{"id":"2","label":"x2"},{"id":"4","label":"x4"}],
         "memory_choices":[{"id":"auto","label":"Automatic"},{"id":"tight","label":"Least memory"}],
         "decode_choices":[{"id":"canvas","label":"Fast"}],"attention_choices":[{"id":"dense","label":"Full"}],
         "precision_choices":[{"id":"auto","label":"Automatic"},{"id":"8bit","label":"8-bit"}],
         "estimate":{"seconds":464,"label":"About 8 min on this Mac (estimate)","peak_bytes":10200547328,
                     "fit":{"level":"recommended","reason":"Peak about 9.5 GB: fastest plan."},"warnings":[],"issues":[],
                     "clip":{"width":768,"height":512,"frames":124,"frames_used":121,"seconds":5.0,"fps":24.0,
                             "out_width":1536,"out_height":1024,"plan":"full","plan_label":"Fastest"}}}
        """#
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(json.utf8))
        XCTAssertTrue(o.videoUpscale)
        XCTAssertEqual(o.factors.map(\.id), ["2", "4"])
        XCTAssertEqual(o.memoryChoices.last?.label, "Least memory")
        XCTAssertEqual(o.precisionChoices.count, 2)
        let c = try XCTUnwrap(o.estimate?.clip)
        XCTAssertEqual(c.framesUsed, 121)
        XCTAssertEqual(c.frames, 124)
        XCTAssertEqual(c.outWidth, 1536)
        XCTAssertEqual(c.planLabel, "Fastest")
        XCTAssertEqual(o.estimate?.fitLevel, "recommended")
    }

    func testOtherModelsHaveNoClipUpscalerFields() throws {
        let o = try JSONDecoder().decode(RequestOptions.self,
                                         from: Data(#"{"model":"z","editable":true,"estimate":{"label":"x"}}"#.utf8))
        XCTAssertFalse(o.videoUpscale)
        XCTAssertTrue(o.memoryChoices.isEmpty)
        XCTAssertNil(o.estimate?.clip)
    }
}
