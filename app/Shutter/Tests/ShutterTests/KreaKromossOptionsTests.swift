import XCTest
@testable import Shutter

/// GET /v1/models/<id>/request-options for Krea 2 Turbo / Kromoss: the recommended realism LoRA toggle decodes,
/// and an older engine's answer (no such keys) leaves it off, exactly like the other optional switches.
final class KreaKromossOptionsTests: XCTestCase {
    func testRealismToggleDecodes() throws {
        let json = """
        {"model": "krea2-turbo-8bit", "kind": "image", "editable": true, "lora": true, "references": 0,
         "texture_fix": false, "texture_fix_default": false,
         "realism_lora": true, "realism_lora_default": true}
        """
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(json.utf8))
        XCTAssertTrue(o.isImage)
        XCTAssertTrue(o.lora)
        XCTAssertTrue(o.realismLora)
        XCTAssertTrue(o.realismLoraDefault)
    }

    func testRealismToggleOffIsDecoded() throws {
        // A model whose options configure no realism LoRA: the sheet still offers it, but starts off.
        let json = #"{"model": "kromoss-8bit", "kind": "image", "lora": true, "realism_lora": true, "realism_lora_default": false}"#
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(json.utf8))
        XCTAssertTrue(o.realismLora)
        XCTAssertFalse(o.realismLoraDefault)
    }

    func testOtherEnginesHaveNoRealismToggle() throws {
        let json = #"{"model": "z-image-turbo-8bit", "kind": "image", "editable": true, "lora": true}"#
        let o = try JSONDecoder().decode(RequestOptions.self, from: Data(json.utf8))
        XCTAssertFalse(o.realismLora)
        XCTAssertFalse(o.realismLoraDefault)
    }
}
