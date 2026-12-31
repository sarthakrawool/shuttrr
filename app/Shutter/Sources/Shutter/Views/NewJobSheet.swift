import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Sheet for POST /v1/jobs: model, prompt, image path, audio path, seed, priority, and an Advanced section
/// (size, frames or duration, steps, guidance, shift, tiled decode, memory step) that starts from the model's
/// defaults and can be changed freely. An upscaler (model task "image-upscale") shows the picture, factor and
/// strength instead of a prompt. An engine without request options shows the plain sheet.
struct NewJobSheet: View {
    @EnvironmentObject private var store: EngineStore
    @ViewEnvironment(\.dismiss) private var dismiss

    let initialModel: String?

    init(initialModel: String? = nil) {
        self.initialModel = initialModel
    }

    @ViewState private var model = ""
    @ViewState private var prompt = ""
    @ViewState private var imagePath = ""
    @ViewState private var audioPath = ""
    @ViewState private var framing = "auto"
    @ViewState private var seed = 42
    @ViewState private var priority = 0
    @ViewState private var durationText = ""
    // Voice models (Fish Audio Drama 3): what the reference clip says, takes, splitting long text
    @ViewState private var refText = ""
    @ViewState private var takes = 1
    @ViewState private var splitText = true
    // Image models (Z-Image): negative prompt, how many pictures, look preset, LoRA
    @ViewState private var negativePrompt = ""
    @ViewState private var imageCount = 1
    @ViewState private var style = ""
    @ViewState private var loraPath = ""
    @ViewState private var loraStrength = 1.0
    /// Reference pictures for models that read them (MiniMax-H3-Image), referred to as <Picture 1>, <Picture 2>, …
    @ViewState private var refPaths: [String] = ["", "", ""]
    @ViewState private var cleanTexture = true
    /// Krea 2 Turbo / Kromoss: the realism LoRA the model ships with (recommended on; off sends loras []).
    @ViewState private var realismLora = true
    /// FastH3 face fix: on (recommended, 1 step) / strong (2 steps) / off.
    @ViewState private var faceFixOn = true
    @ViewState private var faceFixStrong = false
    // Qwen-Image-Edit: Portrait preset (skin LoRA + Preserve face), Preserve face, skin LoRA strength
    @ViewState private var portrait = false
    @ViewState private var preserveFace = "off"
    @ViewState private var skinStrength = 0.6
    // Upscalers (Kandinsky ImageSR 2.0): how many times bigger, and the strength ladder (-1 = the model's own)
    @ViewState private var upscaleFactor = 2
    @ViewState private var videoPath = ""
    @ViewState private var videoFactor = "2"
    /// Kandinsky VSR expert choices (Advanced): memory plan, decode order, attention, precision ("auto" = the engine's)
    @ViewState private var vsrMemory = "auto"
    @ViewState private var vsrDecode = "canvas"
    @ViewState private var vsrAttention = "dense"
    @ViewState private var vsrPrecision = "auto"
    @ViewState private var creativity = -1
    /// Optional Upscale step after a picture or clip (params.upscale; the engine queues the upscaler afterwards).
    @ViewState private var afterUpscale = "off"
    @ViewState private var submitting = false
    @ViewState private var error: String?

    /// Request options of the chosen model; nil while loading and on an engine that has none.
    @ViewState private var options: RequestOptions?
    @ViewState private var draft = RequestDraft()
    @ViewState private var estimate: RequestEstimate?
    /// Testing: SHUTTER_TEST_ADVANCED=1 opens the Advanced section.
    @ViewState private var advancedOpen = ProcessInfo.processInfo.environment["SHUTTER_TEST_ADVANCED"] != nil
    @ViewState private var formHeight: CGFloat = 380
    /// Memory step for this request: starts from the engine's setting.
    @ViewState private var mode = "fast"
    @ViewState private var rungIndex = 0
    @ViewState private var modeTouched = false

    private var editable: Bool { options?.editable == true }
    private var showsMemoryStep: Bool { options != nil && options?.memoryStep != false && store.settings != nil }
    /// A text-to-video model that makes its own sound (MAGI-2 preview and full): no image or audio path field in
    /// the sheet. (The API still accepts a first frame and references for full MAGI-2 through other clients.)
    private var isVideoWithSound: Bool { options?.audio == true && !isImage && !isVoice }
    /// Every form has an Advanced section now: the main form keeps only what most requests need, and seed,
    /// priority, negative prompt, texture, portrait detail, LoRA, upscale, memory step and the video upscaler's
    /// expert choices start at the recommended values in there.
    private var showsAdvanced: Bool { true }

    private struct EstimateKey: Equatable {
        var model: String
        var values: RequestValues
    }

    /// The chosen model makes speech (kind "audio"): the sheet shows the voice fields instead of image/duration.
    private var isVoice: Bool {
        (store.models.first { $0.id == model }?.kind ?? "") == "audio"
    }

    /// The chosen model upscales one picture (task "image-upscale"): the sheet shows the picture, the factor
    /// and the strength instead of a prompt.
    private var isUpscale: Bool {
        (store.models.first { $0.id == model }?.task ?? "") == "image-upscale"
    }

    /// The chosen model upscales a clip (task "video-upscale"): clip, factor and attention instead of a prompt.
    private var isVideoUpscale: Bool {
        (store.models.first { $0.id == model }?.task ?? "") == "video-upscale"
    }

    /// The chosen model makes pictures (kind "image"): prompt, negative prompt, count and style instead of
    /// image / audio paths and duration. An upscaler is kind "image" too, but it has its own form above.
    private var isImage: Bool {
        !isUpscale && (options?.isImage == true || (store.models.first { $0.id == model }?.kind ?? "") == "image")
    }

    private var modelChoices: [ModelInfo] {
        store.installedModels.isEmpty ? store.models : store.installedModels
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: Theme.Space.s1) {
                Text("New request").font(Theme.Fonts.section).foregroundStyle(Theme.Palette.ink)
                Text("Starts with the recommended settings for this Mac.")
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
            }
            .padding([.top, .horizontal], Theme.Space.s5)

            ScrollView {
            VStack(alignment: .leading, spacing: Theme.Space.s4) {
                LabeledField("Model") { modelField }

                if isVoice {
                    voiceFields
                } else if isUpscale {
                    upscaleFields
                } else if isVideoUpscale {
                    videoUpscaleFields
                } else if isImage {
                    imageFields
                } else {
                LabeledField("Prompt") {
                    TextField("", text: $prompt,
                              prompt: Text(isVideoWithSound
                                           ? "What happens and what it sounds like, e.g. a dog barks at a mailman on a rainy porch"
                                           : "Optional"),
                              axis: .vertical)
                        .lineLimit(3...6)
                        .kitField(height: nil)
                        .frame(minHeight: Theme.Metric.promptHeight, alignment: .top)
                }

                if isVideoWithSound {
                    // Preview carries clip_seconds (10 s); full MAGI-2 has no fixed length so this is the generic line.
                    HStack(spacing: Theme.Space.s2) {
                        Image(systemName: "speaker.wave.2.fill").foregroundStyle(Theme.Palette.violet)
                        Text(options?.clipSeconds.map { "Makes a \(RequestValues.text($0)) second clip with sound." }
                             ?? "Makes a clip with sound.")
                            .font(Theme.Fonts.meta)
                            .foregroundStyle(Theme.Palette.ink2)
                    }
                } else {
                HStack(alignment: .top, spacing: Theme.Space.s4) {
                    LabeledField("Image path") {
                        PathField(path: $imagePath, placeholder: "~/Pictures/start.png", types: [.image], title: "image")
                    }
                    LabeledField("Audio path") {
                        PathField(path: $audioPath, placeholder: "~/Music/voice.wav", types: [.audio], title: "audio")
                    }
                }
                }

                if options?.faceFix == true {
                    VStack(alignment: .leading, spacing: Theme.Space.s1) {
                        Toggle("Face fix (recommended)", isOn: $faceFixOn)
                            .help("Re-draws a small face at a bigger size and puts it back: clearer eyes and teeth.")
                        Text(faceFixOn
                             ? "Clearer eyes and teeth when the face is small in the frame. "
                               + (options?.faceFixNote ?? "") + " Skipped when there is no face or it is already large."
                             : "The face as FastH3 draws it.")
                            .font(Theme.Fonts.meta)
                            .foregroundStyle(Theme.Palette.muted)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                }

                if showsAdvanced { advanced }
            }
            .padding(Theme.Space.s5)
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { formHeight = $0 }
            }
            // Testing: SHUTTER_TEST_SCROLL=bottom shows the end of the form (for screenshots).
            .defaultScrollAnchor(ProcessInfo.processInfo.environment["SHUTTER_TEST_SCROLL"] == "bottom" ? .bottom : .top)
            .frame(height: min(formHeight, 520))

            if let error {
                Text(error)
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.danger)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    .padding(.horizontal, Theme.Space.s5)
                    .padding(.bottom, Theme.Space.s3)
            }

            Hairline()

            HStack(spacing: Theme.Space.s3) {
                Spacer(minLength: Theme.Space.s3)
                Button("Cancel") { dismiss() }
                    .buttonStyle(.kit(.line))
                    .keyboardShortcut(.cancelAction)
                    .help("Close without sending (esc)")
                Button("Send") { submit() }
                    .buttonStyle(.kit(.ink))
                    .help("Send the request (⌘↩)")
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(model.isEmpty || submitting)
            }
            .padding(.horizontal, Theme.Space.s5)
            .frame(height: Theme.Metric.toolbarHeight)
        }
        .frame(width: Theme.Metric.sheetWidth)
        .background(PaperBackground(glows: false))
        .tint(Theme.Palette.violet)
        .preferredColorScheme(.light)
        .onAppear {
            if let initialModel, !initialModel.isEmpty {
                model = initialModel
            } else if model.isEmpty, let first = modelChoices.first {
                model = first.id
            }
            adoptEngineMode()
        }
        .onChange(of: store.settings) { _, _ in
            if !modeTouched { adoptEngineMode() }
        }
        .task(id: model) { await loadOptions() }
        .task(id: EstimateKey(model: model, values: draft.values)) { await refreshEstimate() }
        .task(id: vsrBody) { await refreshVideoEstimate() }
    }

    // MARK: Voice (Fish Audio Drama 3)

    private var voiceFields: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s4) {
            LabeledField("Text to speak") {
                TextField("", text: $prompt,
                          prompt: Text("What it should say. [Directions] in brackets set the tone, e.g. [calm, warm]."),
                          axis: .vertical)
                    .lineLimit(3...8)
                    .kitField(height: nil)
                    .frame(minHeight: Theme.Metric.promptHeight, alignment: .top)
            }
            LabeledField("Reference voice (optional)") {
                PathField(path: $audioPath, placeholder: "~/Music/voice.wav", types: [.audio], title: "voice clip")
            }
            if !audioPath.isEmpty {
                LabeledField("What the clip says") {
                    TextField("", text: $refText, prompt: Text("The exact words spoken in the reference clip"),
                              axis: .vertical)
                        .lineLimit(1...3)
                        .kitField(height: nil)
                }
                Text("Only use the voice of someone who agreed to it.")
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
            } else {
                Text("No clip: Drama 3 speaks in its own built-in voice.")
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
            }
        }
    }

    private var voiceAdvanced: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s4) {
            HStack(alignment: .top, spacing: Theme.Space.s4) {
                LabeledField("Takes") {
                    Stepper(value: $takes, in: 1...8) {
                        Text("\(takes)").monospacedDigit()
                    }
                    .help("Several takes of the same text with different seeds; pick the best one")
                    .frame(height: Theme.Metric.fieldHeight)
                }
                .frame(width: 120)
                seedField.frame(width: 140)
                Spacer(minLength: 0)
            }
            Toggle("Split long text into short parts (steadier voice on long scripts)", isOn: $splitText)
                .toggleStyle(.checkbox)
                .font(Theme.Fonts.row)
        }
    }

    // MARK: Image (Z-Image)

    private var imageFields: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s4) {
            LabeledField("Prompt") {
                TextField("", text: $prompt, prompt: Text("What the picture shows, e.g. an old man and his dog on a porch"),
                          axis: .vertical)
                    .lineLimit(3...6)
                    .kitField(height: nil)
                    .frame(minHeight: Theme.Metric.promptHeight, alignment: .top)
            }
            referenceFields
            portraitFields
            HStack(alignment: .top, spacing: Theme.Space.s4) {
                if !(options?.styles ?? []).isEmpty || options?.portrait != true {
                LabeledField("Style") {
                    Picker("Style", selection: $style) {
                        Text("None").tag("")
                        ForEach(options?.styles ?? []) { s in Text(s.label).tag(s.id) }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(maxWidth: .infinity, minHeight: Theme.Metric.fieldHeight, alignment: .leading)
                    .help("Adds words for the look around your prompt")
                }
                }
                LabeledField("Pictures") {
                    Stepper(value: $imageCount, in: 1...8) {
                        Text("\(imageCount)").monospacedDigit()
                    }
                    .help("Several pictures of the same prompt with seeds seed, seed + 1, …")
                    .frame(height: Theme.Metric.fieldHeight)
                }
                .frame(width: 120)
            }
        }
    }

    /// Image settings most requests leave alone: seed, Cleaner texture, negative prompt, then the Portrait
    /// detail (Preserve face, skin strength) on Qwen-Image-Edit.
    private var imageAdvanced: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s4) {
            HStack(alignment: .top, spacing: Theme.Space.s4) {
                seedField.frame(width: 140)
                LabeledField("Negative prompt (optional)") {
                    TextField("", text: $negativePrompt, prompt: Text("Used only when guidance is above 1"))
                        .kitField()
                }
            }
            if options?.textureFix == true {
                VStack(alignment: .leading, spacing: Theme.Space.s1) {
                    Toggle("Cleaner texture (recommended)", isOn: $cleanTexture)
                        .disabled(!referencePaths.isEmpty)
                        .help("Fixes the grainy, crusty look skin, fur and stone can get. Same speed and memory.")
                    Text(referencePaths.isEmpty
                         ? "Smoother skin, fur and stone without losing detail. Turn off for the model's plain look."
                         : "Not used when you add reference pictures.")
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.Palette.muted)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            if options?.realismLora == true {
                VStack(alignment: .leading, spacing: Theme.Space.s1) {
                    Toggle("Recommended realism (LoRA)", isOn: $realismLora)
                        .help("Adds the realism LoRA this model was made with, so skin, light and texture read like a photo.")
                    Text(realismLora
                         ? "On for photos. Turn off for the model's plain look, or set your own Style LoRA."
                         : "The realism LoRA is off: the model's plain look.")
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.Palette.muted)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            portraitDetail
        }
    }

    private var seedField: some View {
        LabeledField("Seed") {
            TextField("", value: $seed, format: .number.grouping(.never)).kitField()
        }
    }

    /// Reference picture paths: the first always, each next one once the one before is filled.
    @ViewBuilder
    private var referenceFields: some View {
        let maxRefs = min(options?.references ?? 0, refPaths.count)
        if maxRefs > 0 {
            VStack(alignment: .leading, spacing: Theme.Space.s2) {
                ForEach(0..<maxRefs, id: \.self) { i in
                    if i == 0 || !refPaths[i - 1].isEmpty {
                        LabeledField(i == 0 ? (options?.referencesRequired == true ? "Picture to edit"
                                                                                       : "Reference pictures (optional)")
                                            : "Picture \(i + 1)") {
                            PathField(path: $refPaths[i], placeholder: "~/Pictures/picture-\(i + 1).jpg",
                                      types: [.image], title: "reference picture")
                        }
                    }
                }
                Text(options?.referencesRequired == true
                     ? "Say what to change, e.g. \"Change her sweater to a green turtleneck\". Add up to two more pictures to combine them."
                     : "Refer to them in the prompt as <Picture 1>, <Picture 2>, e.g. \"Put the woman from <Picture 1> in a rainy street\".")
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    /// Qwen-Image-Edit: the Portrait preset switch, Preserve face (Off / Full / Detail) and the skin LoRA strength
    /// (only while the preset is on). Turning the preset on picks Full; Preserve face can still be changed.
    @ViewBuilder
    private var portraitFields: some View {
        if let o = options, o.portrait {
            VStack(alignment: .leading, spacing: Theme.Space.s3) {
                VStack(alignment: .leading, spacing: Theme.Space.s1) {
                    Toggle("Portrait (keeps the person's face and skin)", isOn: Binding(
                        get: { portrait },
                        set: { on in
                            portrait = on
                            preserveFace = on ? o.portraitPreserveFace : o.preserveFaceDefault
                        }))
                        .help("Adds the skin LoRA and puts the original face back after the edit")
                    Text(portrait && !o.skinLoraInstalled
                         ? "The skin LoRA is not installed: only Preserve face is used."
                         : "For edits of a real person. Leave off for objects, rooms and drawings.")
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.Palette.muted)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    /// Qwen-Image-Edit, in Advanced: Preserve face and the skin LoRA strength (the Portrait switch picks them).
    @ViewBuilder
    private var portraitDetail: some View {
        if let o = options, o.portrait {
                HStack(alignment: .top, spacing: Theme.Space.s4) {
                    LabeledField("Preserve face") {
                        KitSegmented(options: o.preserveFaceChoices.map { KitOption(value: $0.id, label: $0.label) },
                                     selection: $preserveFace)
                            .frame(width: 240)
                            .help("Full: the original face and skin, matched to the new light. Detail: only its fine texture.")
                    }
                    LabeledField("Skin strength") {
                        HStack(spacing: Theme.Space.s2) {
                            Slider(value: $skinStrength, in: o.skinStrengthMin...o.skinStrengthMax, step: 0.05)
                                .tint(Theme.Palette.violet)
                                .disabled(!portrait || !o.skinLoraInstalled)
                            Text(RequestValues.text(skinStrength))
                                .font(Theme.Fonts.row)
                                .monospacedDigit()
                                .frame(width: 36, alignment: .trailing)
                                .foregroundStyle(portrait ? Theme.Palette.ink : Theme.Palette.muted)
                        }
                        .frame(height: Theme.Metric.fieldHeight)
                        .help("How strongly the skin LoRA keeps real skin. Above about 1 the edit may only half happen.")
                    }
                }
        }
    }

    private var referencePaths: [String] {
        let maxRefs = min(options?.references ?? 0, refPaths.count)
        return refPaths.prefix(maxRefs)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .map { ($0 as NSString).expandingTildeInPath }
    }

    @ViewBuilder
    private var loraFields: some View {
        if options?.lora == true {
            HStack(alignment: .top, spacing: Theme.Space.s4) {
                LabeledField("Style LoRA (optional)") {
                    PathField(path: $loraPath, placeholder: "~/Downloads/style-lora.safetensors",
                              types: [.data], title: "LoRA")
                }
                LabeledField("LoRA strength") {
                    HStack(spacing: Theme.Space.s2) {
                        Slider(value: $loraStrength, in: 0...2, step: 0.05)
                            .tint(Theme.Palette.violet)
                            .disabled(loraPath.isEmpty)
                        Text(RequestValues.text(loraStrength))
                            .font(Theme.Fonts.row)
                            .monospacedDigit()
                            .frame(width: 36, alignment: .trailing)
                    }
                    .frame(height: Theme.Metric.fieldHeight)
                }
                .frame(width: 200)
            }
        }
    }

    // MARK: Upscale (Kandinsky ImageSR 2.0)

    /// The strength ladder in plain words at the ends; the middle rungs are just the number.
    private static func strengthLabel(_ level: Int) -> String {
        switch level {
        case 0: return "0 — keeps the picture most faithful"
        case 8: return "8 — invents the most detail"
        default: return "\(level)"
        }
    }

    private var upscaleFields: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s4) {
            Text("Takes one picture and returns it bigger and sharper. No prompt.")
                .font(Theme.Fonts.meta)
                .foregroundStyle(Theme.Palette.muted)
            LabeledField("Picture") {
                PathField(path: $imagePath, placeholder: "~/Pictures/IMG_0143.jpg", types: [.image],
                          title: "picture")
            }
            HStack(alignment: .top, spacing: Theme.Space.s4) {
                LabeledField("Factor") {
                    Picker("Factor", selection: $upscaleFactor) {
                        Text("x2").tag(2)
                        Text("x4").tag(4)
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(maxWidth: .infinity, minHeight: Theme.Metric.fieldHeight, alignment: .leading)
                    .help("The picture comes back that many times its size")
                }
            }
        }
    }

    private var upscaleAdvanced: some View {
            HStack(alignment: .top, spacing: Theme.Space.s4) {
                LabeledField("Strength") {
                    Picker("Strength", selection: $creativity) {
                        Text("Default").tag(-1)
                        ForEach(0...8, id: \.self) { level in
                            Text(Self.strengthLabel(level)).tag(level)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(maxWidth: .infinity, minHeight: Theme.Metric.fieldHeight, alignment: .leading)
                    .help("How much the model may invent. Default is the strength this factor is calibrated to.")
                }
            }
    }

    /// Seed, priority and (on engines without editable values) the duration of a video request.
    private var videoAdvanced: some View {
        HStack(alignment: .top, spacing: Theme.Space.s4) {
            seedField
            LabeledField("Priority") {
                TextField("", value: $priority, format: .number.grouping(.never)).kitField()
                    .help("Higher numbers start first when several requests wait")
            }
            if !editable {
                LabeledField("Duration (seconds)") {
                    TextField("", text: $durationText, prompt: Text("Model default")).kitField()
                }
            }
        }
    }

    private var videoUpscaleFields: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s4) {
            Text("Takes one clip and returns it bigger and sharper. Its sound is kept. No prompt.")
                .font(Theme.Fonts.meta)
                .foregroundStyle(Theme.Palette.muted)
            LabeledField("Clip") {
                PathField(path: $videoPath, placeholder: "~/Movies/clip.mp4", types: [.movie], title: "clip")
            }
            LabeledField("Size") {
                KitSegmented(options: videoFactorOptions, selection: $videoFactor)
            }
            clipCard
        }
    }

    private var videoFactorOptions: [KitOption<String>] {
        let f = options?.factors ?? []
        if f.isEmpty {
            return [KitOption(value: "2", label: "x2"), KitOption(value: "2.25", label: "x2.25"),
                    KitOption(value: "4", label: "x4")]
        }
        return f.map { KitOption(value: $0.id, label: $0.id == "2.25" ? "x2.25" : $0.label) }
    }

    /// What the clip is, what it becomes, and how long and how much memory that takes on this Mac.
    @ViewBuilder
    private var clipCard: some View {
        if let e = estimate, options?.videoUpscale == true {
            VStack(alignment: .leading, spacing: Theme.Space.s2) {
                if let c = e.clip, c.width > 0 {
                    HStack(alignment: .firstTextBaseline, spacing: Theme.Space.s2) {
                        Text(videoPath.isEmpty ? "Example 5 s clip" : (videoPath as NSString).lastPathComponent)
                            .font(Theme.Fonts.rowMedium)
                            .foregroundStyle(Theme.Palette.ink)
                            .lineLimit(1)
                        Spacer(minLength: Theme.Space.s2)
                        Text("\(String(c.width))×\(String(c.height)) → \(String(c.outWidth))×\(String(c.outHeight))")
                            .font(Theme.Fonts.meta.monospacedDigit())
                            .foregroundStyle(Theme.Palette.ink2)
                    }
                    Text(clipLine(c))
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.Palette.ink2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if !e.label.isEmpty || e.peakBytes != nil {
                    Text(memoryLine(e))
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(e.fitLevel == "no_fit" ? Theme.Palette.warn : Theme.Palette.ink2)
                        .fixedSize(horizontal: false, vertical: true)
                        .help(e.basis.isEmpty ? "" : "Time \(e.basis).")
                }
                ForEach(e.issues, id: \.message) { issue in
                    Text(issue.message).font(Theme.Fonts.meta).foregroundStyle(Theme.Palette.danger)
                }
                WarningLines(estimate: e)
            }
            .padding(Theme.Space.s3)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 10).fill(Theme.Palette.ink.opacity(0.04)))
            .contentTransition(.opacity)
        }
    }

    private func clipLine(_ c: ClipFacts) -> String {
        var parts: [String] = []
        if let secs = c.seconds { parts.append(String(format: "%.1f s", secs)) }
        parts.append("\(c.framesUsed) frames")
        var line = parts.joined(separator: ", ")
        if c.frames > c.framesUsed {
            line += c.framesUsed >= 361 ? " (the first 15 s are upscaled)"
                : " (the last \(c.frames - c.framesUsed) frame\(c.frames - c.framesUsed == 1 ? "" : "s") are left out: the model takes 1 + 4n)"
        }
        return line
    }

    private func memoryLine(_ e: RequestEstimate) -> String {
        if e.fitLevel == "no_fit" { return e.fitReason }
        var bits: [String] = []
        if !e.label.isEmpty { bits.append(e.label) }
        if let p = e.peakBytes, p > 0 {
            let gb = Double(p) / 1_073_741_824
            let plan = e.clip?.planLabel ?? ""
            let parts = plan.components(separatedBy: ", ")
            let what = plan.isEmpty ? "" : " (\(parts[0].lowercased()) plan" + (parts.count > 1 ? ", " + parts.dropFirst().joined(separator: ", ") : "") + ")"
            bits.append(String(format: "uses about %.1f GB at its peak", gb) + what)
        }
        return bits.joined(separator: ", ") + "."
    }

    /// The fields the clip estimate depends on (re-asked 300 ms after the last change).
    private var vsrBody: [String: String] {
        guard isVideoUpscale else { return [:] }
        var b = ["upscale_factor": videoFactor, "memory": vsrMemory, "decode": vsrDecode, "attention": vsrAttention,
                 "precision": vsrPrecision]
        let v = videoPath.trimmingCharacters(in: .whitespacesAndNewlines)
        if !v.isEmpty { b["video"] = (v as NSString).expandingTildeInPath }
        return b
    }

    private func refreshVideoEstimate() async {
        guard isVideoUpscale, options?.videoUpscale == true else { return }
        try? await Task.sleep(for: .milliseconds(300))
        guard !Task.isCancelled else { return }
        if let e = try? await APIClient.current().estimate(model: model, body: vsrBody), !Task.isCancelled {
            estimate = e
        }
    }

    /// Kandinsky VSR's expert choices: hidden under Advanced, every one starts on what the engine picks.
    @ViewBuilder
    private var videoUpscaleAdvanced: some View {
        if let o = options, o.videoUpscale {
            VStack(alignment: .leading, spacing: Theme.Space.s4) {
                LabeledField("Memory use") {
                    KitSegmented(options: o.memoryChoices.map { KitOption(value: $0.id, label: $0.label) },
                                 selection: $vsrMemory)
                    Text(vsrMemory == "auto"
                         ? "Picks the fastest plan that fits what this Mac has free when the clip starts."
                         : "Smaller plans decode in smaller pieces (the same clip, a little slower); the least memory plan also keeps the model in 8-bit.")
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.Palette.ink2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                HStack(alignment: .top, spacing: Theme.Space.s4) {
                    LabeledField("Decoding") {
                        Picker("Decoding", selection: $vsrDecode) {
                            ForEach(o.decodeChoices) { Text($0.label).tag($0.id) }
                        }
                        .labelsHidden().pickerStyle(.menu)
                        .help("Reference decodes every tile on its own, as the original code does: about 1.7x slower")
                    }
                    LabeledField("Attention") {
                        Picker("Attention", selection: $vsrAttention) {
                            ForEach(o.attentionChoices) { Text($0.label).tag($0.id) }
                        }
                        .labelsHidden().pickerStyle(.menu)
                        .help("Sparse is what the released model computes on NVIDIA GPUs")
                    }
                }
                LabeledField("Model precision") {
                    Picker("Model precision", selection: $vsrPrecision) {
                        ForEach(o.precisionChoices) { Text($0.label).tag($0.id) }
                    }
                    .labelsHidden().pickerStyle(.menu)
                    .help("8-bit and 4-bit use less memory; they are not faster")
                }
            }
        }
    }

    // MARK: Advanced

    private var advanced: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s3) {
            Hairline()
            HStack(spacing: Theme.Space.s2) {
                Button {
                    withAnimation(Motion.smooth) { advancedOpen.toggle() }
                } label: {
                    HStack(spacing: Theme.Space.s2) {
                        Image(systemName: "chevron.right")
                            .font(.system(size: 10, weight: .semibold))
                            .rotationEffect(.degrees(advancedOpen ? 90 : 0))
                        Text("Advanced").font(Theme.Fonts.rowMedium)
                    }
                    .foregroundStyle(Theme.Palette.ink)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(advancedOpen ? "Hide advanced settings" : "Show advanced settings")
                Spacer(minLength: Theme.Space.s3)
                if (editable || estimate != nil) && !isVideoUpscale { EstimateLine(estimate: estimate) }
            }
            if (editable || estimate != nil) && !isVideoUpscale { WarningLines(estimate: estimate) }

            if !advancedOpen {
                Text(recommendedSummary)
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
                    .fixedSize(horizontal: false, vertical: true)
                    .transition(.opacity)
            }

            if advancedOpen {
                VStack(alignment: .leading, spacing: Theme.Space.s4) {
                    if editable, let options {
                        RequestValueFields(draft: $draft, options: options, estimate: estimate)
                    }
                    if isVoice {
                        voiceAdvanced
                    } else if isUpscale {
                        upscaleAdvanced
                    } else if isVideoUpscale {
                        EmptyView()
                    } else if isImage {
                        imageAdvanced
                    } else {
                        videoAdvanced
                    }
                    loraFields
                    if isVideoUpscale { videoUpscaleAdvanced }
                    if offersUpscale || videoUpscaleMissing { upscaleAfter }
                    if options?.faceFix == true && faceFixOn { faceFixStrength }
                    if showsMemoryStep { memoryStep }
                    HStack {
                        Spacer()
                        Button("Back to Recommended") { resetToRecommended() }
                            .buttonStyle(.kit(.line, small: true))
                            .disabled(isRecommended)
                            .help("Every setting back to what this Mac is recommended for this model")
                    }
                }
                .transition(.opacity)
            }
        }
    }

    /// The mode a request starts in: the model's recommended one, else the engine's setting.
    private var recommendedModeValue: String {
        if let r = options?.recommendedMode, !r.isEmpty { return r }
        return store.settings?.mode ?? "fast"
    }

    private var modeLabel: String {
        switch mode {
        case "adaptive": return "Adaptive memory"
        case "low_memory": return "Low memory"
        default: return "Fast"
        }
    }

    /// "Recommended for this Mac: 1024x1024 · 8 steps · Adaptive memory", or what was changed.
    private var recommendedSummary: String {
        var parts: [String] = []
        if editable { parts.append(draft.values.summary) }
        if showsMemoryStep { parts.append(modeLabel) }
        let body = parts.filter { !$0.isEmpty }.joined(separator: " · ")
        let lead = isRecommended ? "Recommended for this Mac" : "Changed from the recommended settings"
        return body.isEmpty ? lead + "." : "\(lead): \(body)"
    }

    private var isRecommended: Bool {
        if let options, editable, draft != RequestDraft(options.defaults, image: options.isImage) { return false }
        if showsMemoryStep && mode != recommendedModeValue { return false }
        if let o = options {
            if o.textureFix && cleanTexture != o.textureFixDefault { return false }
            if o.realismLora && realismLora != o.realismLoraDefault { return false }
            if o.faceFix && (faceFixOn != (o.faceFixDefault != "off") || faceFixStrong != (o.faceFixDefault == "strong")) {
                return false
            }
            if o.portrait {
                let face = portrait ? o.portraitPreserveFace : o.preserveFaceDefault
                if preserveFace != face || skinStrength != o.skinStrengthDefault { return false }
            }
        }
        return seed == 42 && priority == 0 && negativePrompt.isEmpty && loraPath.isEmpty && creativity == -1
            && afterUpscale == "off" && takes == 1 && splitText && durationText.isEmpty
            && vsrMemory == "auto" && vsrDecode == "canvas" && vsrAttention == "dense" && vsrPrecision == "auto"
    }

    private func resetToRecommended() {
        if let o = options {
            draft = RequestDraft(o.defaults, image: o.isImage)
            cleanTexture = o.textureFixDefault
            realismLora = o.realismLoraDefault
            faceFixOn = o.faceFixDefault != "off"
            faceFixStrong = o.faceFixDefault == "strong"
            preserveFace = portrait ? o.portraitPreserveFace : o.preserveFaceDefault
            skinStrength = o.skinStrengthDefault
        }
        adoptEngineMode()
        mode = recommendedModeValue
        modeTouched = false
        seed = 42
        priority = 0
        negativePrompt = ""
        loraPath = ""
        loraStrength = 1.0
        creativity = -1
        afterUpscale = "off"
        takes = 1
        splitText = true
        durationText = ""
        vsrMemory = "auto"
        vsrDecode = "canvas"
        vsrAttention = "dense"
        vsrPrecision = "auto"
    }

    private static let faceFixChoices = [KitOption(value: false, label: "Normal (recommended)"),
                                         KitOption(value: true, label: "Stronger")]

    /// FastH3 face fix strength: 1 refine step (keeps the person's look) or 2 (sharper, can add make-up).
    private var faceFixStrength: some View {
        LabeledField("Face fix strength") {
            KitSegmented(options: Self.faceFixChoices, selection: $faceFixStrong)
            Text(faceFixStrong ? "Two steps: sharper, but the face can change a little (more make-up, more contrast)."
                 : "One step: clearer eyes and teeth, the same person.")
                .font(Theme.Fonts.meta)
                .foregroundStyle(Theme.Palette.ink2)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// An installed upscaler for what this model makes (task image-upscale / video-upscale).
    private var offersUpscale: Bool {
        guard !isUpscale, !isVideoUpscale, !isVoice, let m = store.models.first(where: { $0.id == model }) else { return false }
        let want = m.kind == "image" ? "image-upscale" : (m.kind == "video" ? "video-upscale" : "")
        return !want.isEmpty && store.models.contains { $0.task == want }
    }

    /// A video model while no clip upscaler is installed: the row says where to get one.
    private var videoUpscaleMissing: Bool {
        guard !isVideoUpscale, !isVoice, let m = store.models.first(where: { $0.id == model }), m.kind == "video"
        else { return false }
        return !store.models.contains { $0.task == "video-upscale" }
    }

    private static let upscaleChoices = [KitOption(value: "off", label: "Off"),
                                         KitOption(value: "2x", label: "2x"),
                                         KitOption(value: "4x", label: "4x")]

    private var makesClips: Bool { (store.models.first { $0.id == model }?.kind ?? "") == "video" }

    private var upscaleAfter: some View {
        LabeledField("Upscale after") {
            if videoUpscaleMissing {
                Text("Download Kandinsky VSR 2.0 from Download a Model to make clips bigger and sharper after they are made.")
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.ink2)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                KitSegmented(options: Self.upscaleChoices, selection: $afterUpscale)
                Text(afterUpscale == "off" ? "The result as the model makes it."
                     : makesClips
                     ? "When the clip is done, Kandinsky VSR makes it \(afterUpscale) bigger in a second request. It waits for free memory on its own and can take longer than the clip itself."
                     : "A second request upscales the result \(afterUpscale) with Kandinsky ImageSR once it is done.")
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.ink2)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private static let modes = [KitOption(value: "fast", label: "Fast"),
                                KitOption(value: "adaptive", label: "Adaptive"),
                                KitOption(value: "low_memory", label: "Low memory")]

    /// The mode choices, the recommended one marked (FastH3: Adaptive).
    private var modeOptions: [KitOption<String>] {
        let rec = options?.recommendedMode ?? ""
        return Self.modes.map { o in
            o.value == rec ? KitOption(value: o.value, label: o.label + " (Recommended)") : o
        }
    }

    @ViewBuilder
    private var memoryStep: some View {
        if let settings = store.settings {
            LabeledField("Memory") {
                KitSegmented(options: modeOptions,
                             selection: Binding(get: { mode }, set: { mode = $0; modeTouched = true }))
                if mode == "adaptive" {
                    Text("Uses more memory while the Mac has it free and gives it back when other apps need it. "
                         + (options?.recommendedMode == "adaptive" ? "Recommended for this model." : "Models without it run as Fast."))
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.Palette.ink2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if mode == "low_memory", !settings.ladder.isEmpty {
                    StepSlider(count: settings.ladder.count,
                               index: Binding(get: { min(rungIndex, settings.ladder.count - 1) },
                                              set: { rungIndex = $0; modeTouched = true }),
                               label: { i in settings.ladder.indices.contains(i) ? settings.ladder[i].label : "" })
                    if settings.ladder.indices.contains(rungIndex) {
                        Text(settings.ladder[rungIndex].label)
                            .font(Theme.Fonts.meta)
                            .foregroundStyle(Theme.Palette.ink2)
                            .lineLimit(1)
                    }
                }
            }
        }
    }

    private func adoptEngineMode() {
        guard let s = store.settings else { return }
        mode = s.mode
        rungIndex = s.index(for: s.efficiency)
    }

    /// Prefills the Advanced fields from the chosen model's defaults. Older engines (404) and errors leave
    /// `options` nil, which hides the section.
    private func loadOptions() async {
        if options?.model != model {
            options = nil
            estimate = nil
        }
        guard !model.isEmpty else { return }
        let loaded = try? await APIClient.current().requestOptions(model: model)
        guard !Task.isCancelled, let loaded else { return }
        options = loaded
        if !modeTouched, !loaded.recommendedMode.isEmpty { mode = loaded.recommendedMode }
        draft = RequestDraft(loaded.defaults, options: loaded)
        cleanTexture = loaded.textureFixDefault
        realismLora = loaded.realismLoraDefault
        faceFixOn = loaded.faceFixDefault != "off"
        faceFixStrong = loaded.faceFixDefault == "strong"
        portrait = loaded.portraitDefault
        preserveFace = loaded.portraitDefault ? loaded.portraitPreserveFace : loaded.preserveFaceDefault
        skinStrength = loaded.skinStrengthDefault
        estimate = loaded.estimate
        // Testing: SHUTTER_TEST_FRAMES=<n> and SHUTTER_TEST_UNTILED=1 change the fields (for screenshots).
        let env = ProcessInfo.processInfo.environment
        if let f = env["SHUTTER_TEST_FRAMES"] { draft.frames = f }
        if env["SHUTTER_TEST_UNTILED"] != nil { draft.vaeTile = false }
        // Testing: SHUTTER_TEST_PROMPT / SHUTTER_TEST_PICTURE fill the fields, SHUTTER_TEST_PORTRAIT=1 turns the
        // Portrait preset on, SHUTTER_TEST_SUBMIT=<seconds> presses Start after that many seconds (screenshot first).
        if let t = env["SHUTTER_TEST_PROMPT"] { prompt = t }
        if let pic = env["SHUTTER_TEST_PICTURE"] { refPaths[0] = pic }
        if let clip = env["SHUTTER_TEST_CLIP"], loaded.videoUpscale { videoPath = clip }
        if env["SHUTTER_TEST_PORTRAIT"] != nil, loaded.portrait {
            portrait = true
            preserveFace = loaded.portraitPreserveFace
        }
        if let wait = env["SHUTTER_TEST_SUBMIT"].flatMap(Double.init) {
            try? await Task.sleep(nanoseconds: UInt64(wait * 1_000_000_000))
            if !Task.isCancelled { submit() }
        }
    }

    /// The estimate follows the fields, 300 ms after the last change.
    private func refreshEstimate() async {
        guard let options, options.editable, options.model == model else { return }
        if draft == RequestDraft(options.defaults, options: options), let e = options.estimate {
            estimate = e
            return
        }
        try? await Task.sleep(for: .milliseconds(300))
        guard !Task.isCancelled else { return }
        if let e = try? await APIClient.current().estimate(model: model, values: draft.values), !Task.isCancelled {
            estimate = e
        }
    }

    @ViewBuilder
    private var modelField: some View {
        if modelChoices.isEmpty {
            TextField("", text: $model, prompt: Text("longcat-avatar-1.6-8bit")).kitField()
        } else {
            Picker("Model", selection: $model) {
                ForEach(modelChoices) { m in
                    Text(m.installed ? m.id : "\(m.id) (not installed)").tag(m.id)
                }
            }
            .labelsHidden()
            .pickerStyle(.menu)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func submit() {
        let trimmedDuration = durationText.trimmingCharacters(in: .whitespaces)
        var duration: Double?
        if !trimmedDuration.isEmpty {
            guard let d = Double(trimmedDuration), d > 0 else {
                error = "Duration must be a number of seconds, or empty for the model default."
                return
            }
            duration = d
        }
        if editable, let problem = draft.problem {
            error = problem
            advancedOpen = true
            return
        }
        if isImage {
            if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                error = "Write what the picture should show."
                return
            }
            if options?.referencesRequired == true && referencePaths.isEmpty {
                error = "Choose the picture to edit."
                return
            }
            if let missing = referencePaths.first(where: { !FileManager.default.fileExists(atPath: $0) }) {
                error = "Reference picture not found: \((missing as NSString).lastPathComponent)"
                return
            }
            if !loraPath.isEmpty && !FileManager.default.fileExists(atPath: (loraPath as NSString).expandingTildeInPath) {
                error = "The LoRA file was not found."
                advancedOpen = true
                return
            }
        }
        if isVoice {
            if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                error = "Write the text to speak."
                return
            }
            if !audioPath.isEmpty && refText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                error = "Type what the reference clip says, so the voice can be copied."
                return
            }
        }
        if isVideoUpscale && videoPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            error = "Choose the clip to upscale."
            return
        }
        if isUpscale && imagePath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            error = "Choose the picture to upscale."
            return
        }
        var req = NewJobRequest(
            model: model,
            prompt: prompt.trimmingCharacters(in: .whitespacesAndNewlines),
            image: imagePath.isEmpty ? nil : (imagePath as NSString).expandingTildeInPath,
            audio: audioPath.isEmpty ? nil : (audioPath as NSString).expandingTildeInPath,
            output: nil,
            framing: framing,
            durationS: editable ? nil : duration,
            seed: seed,
            priority: priority
        )
        // The request carries exactly what the sheet shows.
        var params: [String: JSONValue] = [:]
        if isVoice {
            req.image = nil
            req.durationS = nil
            if !audioPath.isEmpty { params["ref_text"] = .string(refText.trimmingCharacters(in: .whitespacesAndNewlines)) }
            if takes > 1 { params["takes"] = .number(Double(takes)) }
            params["max_chars"] = .number(splitText ? 120 : 300)
        }
        if isVideoUpscale {
            req.image = nil
            req.audio = nil
            req.durationS = nil
            req.inputs = ["video": (videoPath as NSString).expandingTildeInPath]
            params["upscale_factor"] = .number(Double(videoFactor) ?? 2)
            if vsrMemory != "auto" { params["memory"] = .string(vsrMemory) }
            if vsrDecode != "canvas" { params["decode"] = .string(vsrDecode) }
            if vsrAttention != "dense" { params["attention"] = .string(vsrAttention) }
            if vsrPrecision != "auto" { params["precision"] = .string(vsrPrecision) }
        } else if isUpscale {
            req.audio = nil
            req.durationS = nil
            params["upscale_factor"] = .number(Double(upscaleFactor))
            if creativity >= 0 { params["creativity"] = .number(Double(creativity)) }
        } else if isImage {
            req.image = nil
            req.durationS = nil
            let neg = negativePrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            if !neg.isEmpty { req.negativePrompt = neg }
            if imageCount > 1 { params["count"] = .number(Double(imageCount)) }
            if !style.isEmpty { params["style"] = .string(style) }
            let refs = referencePaths
            if !refs.isEmpty { params["images"] = .array(refs.map { .string($0) }) }
            if options?.textureFix == true && refs.isEmpty { params["texture_fix"] = .bool(cleanTexture) }
            if options?.portrait == true {
                params["preset"] = .string(portrait ? "portrait" : "none")
                params["preserve_face"] = .string(preserveFace)
                if portrait { params["skin_strength"] = .number(skinStrength) }
            }
            if !loraPath.isEmpty && loraStrength != 0 {
                params["loras"] = .array([.object(["path": .string((loraPath as NSString).expandingTildeInPath),
                                                   "strength": .number(loraStrength)])])
            } else if options?.realismLora == true && !realismLora {
                // realism off: an empty list means "no LoRA" and wins over the model's default_loras
                params["loras"] = .array([])
            }
            if editable {
                let v = draft.values
                req.width = v.width
                req.height = v.height
                req.steps = v.steps
                req.guidance = v.guidance
            }
        } else if editable && !isVoice {
            let v = draft.values
            req.width = v.width
            req.height = v.height
            req.frames = v.frames
            req.steps = v.steps
            req.guidance = v.guidance
            if let shift = v.shift { params["shift"] = .number(shift) }
            if let ag = v.audioGuidance { params["audio_guidance"] = .number(ag) }
            // Full MAGI-2 shows the toggle too, but its adapter ignores vae_tile (there is no tiled decode there).
            if draft.fixedFrames == nil { params["vae_tile"] = .bool(draft.vaeTile) }
        }
        if isVideoWithSound {
            req.image = nil
            req.audio = nil
        }
        if options?.faceFix == true && !isImage && !isVoice && !isUpscale && !isVideoUpscale {
            params["face_fix"] = .string(faceFixOn ? (faceFixStrong ? "strong" : "on") : "off")
        }
        if offersUpscale && afterUpscale != "off" { params["upscale"] = .string(afterUpscale) }
        if showsMemoryStep, let settings = store.settings {
            req.mode = mode
            if mode == "low_memory", settings.ladder.indices.contains(rungIndex) {
                params["efficiency"] = .number(settings.ladder[rungIndex].at)
            }
        }
        if !params.isEmpty { req.params = params }
        submitting = true
        error = nil
        Task { @MainActor in
            let ok = await store.submit(req)
            submitting = false
            if ok {
                dismiss()
            } else {
                error = store.lastError ?? "Could not send the request."
                store.lastError = nil
            }
        }
    }
}

/// 12 pt label above a control.
struct LabeledField<Content: View>: View {
    let label: String
    @ViewBuilder var content: () -> Content

    init(_ label: String, @ViewBuilder content: @escaping () -> Content) {
        self.label = label
        self.content = content
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s2) {
            Text(label).font(Theme.Fonts.meta).foregroundStyle(Theme.Palette.muted)
            content()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// Editable path with a "Choose…" button that opens a file panel.
struct PathField: View {
    @ViewBinding var path: String
    let placeholder: String
    let types: [UTType]
    let title: String

    var body: some View {
        HStack(spacing: Theme.Space.s2) {
            TextField("", text: $path, prompt: Text(placeholder))
                .kitField()
                .help(path)
            Button("Choose…") { choose() }
                .buttonStyle(.kit(.line, small: true))
        }
    }

    @MainActor
    private func choose() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = types
        panel.message = "Choose the \(title) file"
        if panel.runModal() == .OK, let url = panel.url {
            path = url.path
        }
    }
}
