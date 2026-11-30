// qwen-facedetect: reads image paths (one per line) on stdin and prints one JSON line per image:
// {"f": path, "w": W, "h": H, "faces": [{"box": [x, y, w, h], "points": [[x, y], ...]}, ...]}
// in pixels, top-left origin, largest face first. "points" are Apple Vision's face landmarks (allPoints).
// Built on first use by shutter/families/qwenimage/face.py (swiftc, macOS only).
import AppKit
import Foundation
import Vision

while let line = readLine() {
    let path = line.trimmingCharacters(in: .whitespaces)
    if path.isEmpty { continue }
    var faces: [[String: Any]] = []
    var W = 0.0, H = 0.0
    if let img = NSImage(contentsOfFile: path),
       let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) {
        W = Double(cg.width); H = Double(cg.height)
        let req = VNDetectFaceLandmarksRequest()
        try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
        for o in (req.results ?? []) {
            let b = o.boundingBox
            var pts: [[Double]] = []
            if let all = o.landmarks?.allPoints {
                for p in all.pointsInImage(imageSize: CGSize(width: W, height: H)) {
                    pts.append([Double(p.x), H - Double(p.y)])
                }
            }
            faces.append(["box": [b.minX * W, (1 - b.maxY) * H, b.width * W, b.height * H], "points": pts])
        }
        faces.sort { (($0["box"] as! [Double])[2] * ($0["box"] as! [Double])[3]) >
                     (($1["box"] as! [Double])[2] * ($1["box"] as! [Double])[3]) }
    }
    let d = try! JSONSerialization.data(withJSONObject: ["f": path, "w": W, "h": H, "faces": faces])
    print(String(data: d, encoding: .utf8)!)
    fflush(stdout)
}
