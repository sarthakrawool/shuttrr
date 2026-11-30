import XCTest
@testable import Shutter

/// GET /v1/models/<id>/request-options for Qwen-Image-Edit: the Portrait preset controls decode, and an older
/// engine's answer (no such keys) leaves them off.
final class QwenEditOptionsTests: XCTestCase {
    func testPortraitControlsDecode() throws {
        let json = """
        {"model": "qwen-image-edit-2511", "kind": "image", "editable": false, "defaults": {}, "references": 3,
         "references_required": true, "lora": true, "portrait": true, "portrait_default": false,
         "preserve_face_choices": [{"id": "off", "label": "Off"}, {"id": "full", "label": "Full"},
                                   {"id": "detail", "label": "Detail"}],
         "preserve_face_default": "off", "portrait_preserve_face": "full", "skin_strength_default": 0.6,
         "skin_strength_min": 0, "skin_strength_max": 1.5, "skin_lora_installed": true, "estimate": null}
        """
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(json.utf8))
        XCTAssertTrue(o.isImage)
        XCTAssertFalse(o.editable)            // no size fields: the edit keeps the picture's shape
        XCTAssertTrue(o.referencesRequired)
        XCTAssertTrue(o.portrait)
        XCTAssertEqual(o.preserveFaceChoices.map(\.id), ["off", "full", "detail"])
        XCTAssertEqual(o.portraitPreserveFace, "full")
        XCTAssertEqual(o.skinStrengthDefault, 0.6, accuracy: 1e-9)
        XCTAssertTrue(o.skinLoraInstalled)
    }

    func testOtherImageModelsHaveNoPortraitControls() throws {
        let json = #"{"model": "z-image-turbo-8bit", "kind": "image", "editable": true, "lora": true}"#
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(json.utf8))
        XCTAssertFalse(o.portrait)
        XCTAssertFalse(o.referencesRequired)
        XCTAssertTrue(o.preserveFaceChoices.isEmpty)
    }
}
