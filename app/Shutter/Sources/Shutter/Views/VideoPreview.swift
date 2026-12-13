import AVKit
import AppKit
import SwiftUI

extension Job {
    /// The clip this request wrote, for video models (Wan, LongCat, MAGI-2 with its sound track).
    var videoOutputs: [String] {
        let list = (result["outputs"]?.arrayValue ?? []).compactMap(\.stringValue)
        let all = list.isEmpty ? [outputPath].compactMap { $0 } : list
        return all.filter { ["mp4", "mov", "m4v"].contains(URL(fileURLWithPath: $0).pathExtension.lowercased()) }
    }

    /// The engine said the clip has a sound track (result "audio": true).
    var videoHasSound: Bool {
        if case .bool(true)? = result["audio"] { return true }
        return false
    }
}

/// Play button of a finished video request; opens the clip in a player (with its sound) in a popover.
struct VideoThumbButton: View {
    let files: [String]
    var sound = false
    @ViewState private var showing = false

    var body: some View {
        Button { showing.toggle() } label: {
            Image(systemName: "play.rectangle.fill")
        }
        .buttonStyle(.kit(.line, small: true))
        .help(sound ? "Play the clip (with sound)" : "Play the clip")
        .accessibilityLabel("Play the clip")
        .popover(isPresented: $showing, arrowEdge: .leading) {
            VideoPreviewPanel(files: files, sound: sound)
        }
    }
}

/// The clip player, hosted through AppKit's AVPlayerView. AVKit's SwiftUI `VideoPlayer`
/// aborts the process here (macOS 27.2 + CommandLineTools build): its overlay class
/// `VideoPlayerView` fails to resolve the AVPlayerView superclass metadata at view-graph
/// init, so it must not enter the hierarchy (crash: `_AVKit_SwiftUI` getSuperclassMetadata).
private struct VideoPlayerHost: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView(frame: .zero)
        view.player = player
        view.controlsStyle = .inline
        return view
    }

    func updateNSView(_ nsView: AVPlayerView, context: Context) {
        if nsView.player !== player { nsView.player = player }
    }
}

/// One request's clip in an AVKit player (sound included when the file has a track), with Open and Reveal.
struct VideoPreviewPanel: View {
    let files: [String]
    var sound = false
    @ViewState private var index = 0
    @ViewState private var player: AVPlayer?

    private var path: String { files.indices.contains(index) ? files[index] : (files.first ?? "") }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s3) {
            Group {
                if let player {
                    VideoPlayerHost(player: player)
                } else {
                    Image(systemName: "film").foregroundStyle(Theme.Palette.muted)
                }
            }
            .frame(width: 420, height: 420)
            .background(Color.black.opacity(0.9))
            .clipShape(RoundedRectangle(cornerRadius: 10))
            if files.count > 1 {
                Picker("Clip", selection: $index) {
                    ForEach(files.indices, id: \.self) { i in Text("Clip \(i + 1)").tag(i) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }
            HStack(spacing: Theme.Space.s2) {
                if sound {
                    Image(systemName: "speaker.wave.2.fill")
                        .foregroundStyle(Theme.Palette.violet)
                        .help("This clip has sound")
                }
                Text(URL(fileURLWithPath: path).lastPathComponent)
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: Theme.Space.s3)
                Button("Open") { NSWorkspace.shared.open(URL(fileURLWithPath: path)) }
                    .buttonStyle(.kit(.line, small: true))
                Button("Reveal in Finder") {
                    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
                }
                .buttonStyle(.kit(.ink, small: true))
            }
        }
        .padding(Theme.Space.s4)
        .frame(width: 452)
        .background(PaperBackground(glows: false))
        .preferredColorScheme(.light)
        .onAppear { load() }
        .onChange(of: index) { _, _ in load() }
        .onDisappear {
            player?.pause()
            player = nil
        }
    }

    private func load() {
        player?.pause()
        guard FileManager.default.fileExists(atPath: path) else {
            player = nil
            return
        }
        let p = AVPlayer(url: URL(fileURLWithPath: path))
        player = p
        p.play()
    }
}
