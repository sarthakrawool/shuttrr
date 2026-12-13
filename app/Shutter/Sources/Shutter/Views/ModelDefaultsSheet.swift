import SwiftUI

/// A model's own defaults: the values every new request for it starts from. Saved by the engine
/// (PUT /v1/models/<id>/defaults), so they survive updates; "Reset to this Mac's defaults" removes them (DELETE).
struct ModelDefaultsSheet: View {
    @EnvironmentObject private var store: EngineStore
    let model: ModelInfo
    let onDone: () -> Void

    private enum Phase { case loading, ready, unsupported, failed(String) }

    @ViewState private var phase: Phase = .loading
    @ViewState private var options: RequestOptions?
    @ViewState private var draft = RequestDraft()
    @ViewState private var estimate: RequestEstimate?
    @ViewState private var busy = false
    @ViewState private var error: String?
    @ViewState private var vaePick = ""
    @ViewState private var vaeBusy = false
    @ViewState private var vaeNote: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: Theme.Space.s1) {
                Text("Defaults for \(model.displayName)")
                    .font(Theme.Fonts.section)
                    .foregroundStyle(Theme.Palette.ink)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text("New requests start from these values. You can still change them for each request.")
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding([.top, .horizontal], Theme.Space.s5)

            VStack(alignment: .leading, spacing: Theme.Space.s4) { content }
                .padding(Theme.Space.s5)

            Hairline()

            HStack(spacing: Theme.Space.s3) {
                if let options, options.editable {
                    Button("Reset to This Mac's Defaults") { reset() }
                        .buttonStyle(.kit(.line))
                        .disabled(busy || options.userDefaults.isEmpty)
                        .help(options.userDefaults.isEmpty ? "Nothing saved: these are this Mac's defaults already."
                                                           : "Remove your saved values for this model.")
                }
                Spacer(minLength: Theme.Space.s3)
                Button(canSave ? "Cancel" : "Done", action: onDone)
                    .buttonStyle(.kit(.line))
                    .keyboardShortcut(.cancelAction)
                if canSave {
                    Button("Save") { save() }
                        .buttonStyle(.kit(.ink))
                        .keyboardShortcut(.return, modifiers: .command)
                        .disabled(busy || options.map { draft == RequestDraft($0.defaults, options: $0) } ?? true)
                }
            }
            .padding(.horizontal, Theme.Space.s5)
            .frame(height: Theme.Metric.toolbarHeight)
        }
        .frame(width: Theme.Metric.sheetWidth)
        .background(PaperBackground(glows: false))
        .tint(Theme.Palette.violet)
        .preferredColorScheme(.light)
        .task { await load() }
        .task(id: draft.values) { await refreshEstimate() }
    }

    private var canSave: Bool { options?.editable == true }

    @ViewBuilder
    private var content: some View {
        switch phase {
        case .loading:
            HStack(spacing: Theme.Space.s2) {
                ProgressView().controlSize(.small)
                Text("Reading the defaults…").font(Theme.Fonts.row).foregroundStyle(Theme.Palette.ink2)
            }
        case .unsupported:
            note("This engine version has no editable defaults. Update Shuttrr to change them.")
        case .failed(let message):
            note(message, color: Theme.Palette.danger)
        case .ready:
            if let options, let vae = options.vae {
                vaeSection(vae)
                Hairline()
            }
            if let options, options.editable {
                RequestValueFields(draft: $draft, options: options, estimate: estimate)
                Hairline()
                VStack(alignment: .leading, spacing: Theme.Space.s1) {
                    HStack(spacing: Theme.Space.s2) {
                        Text("This Mac's defaults").font(Theme.Fonts.metaMedium).foregroundStyle(Theme.Palette.ink2)
                        Spacer(minLength: Theme.Space.s3)
                        EstimateLine(estimate: estimate)
                    }
                    Text(options.macDefaults.summary)
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.Palette.muted)
                        .fixedSize(horizontal: false, vertical: true)
                    WarningLines(estimate: estimate)
                }
                if let error { note(error, color: Theme.Palette.danger) }
            } else {
                note("This model has no editable settings. Seed and memory step can be set for each request.")
            }
        }
    }

    /// Picture decoder (MiniMax-H3-Image): Smooth VAE (recommended) or the original. Applied at once (it is not one
    /// of the request values); a decoder that is not on this Mac is downloaded then, and both stay once fetched.
    @ViewBuilder
    private func vaeSection(_ vae: VAEOptions) -> some View {
        VStack(alignment: .leading, spacing: Theme.Space.s2) {
            HStack(spacing: Theme.Space.s3) {
                Text("Picture decoder (VAE)").font(Theme.Fonts.metaMedium).foregroundStyle(Theme.Palette.ink2)
                Spacer(minLength: Theme.Space.s3)
                if vaeBusy { ProgressView().controlSize(.small) }
                Picker("Picture decoder (VAE)", selection: $vaePick) {
                    ForEach(vae.choices) { c in Text(c.label).tag(c.id) }
                }
                .pickerStyle(.radioGroup)
                .horizontalRadioGroupLayout()
                .labelsHidden()
                .fixedSize()
                .disabled(vaeBusy || !store.connection.isConnected)
                .onChange(of: vaePick) { _, new in
                    if !new.isEmpty, new != options?.vae?.selected { applyVAE(new) }
                }
            }
            if let c = vae.choice(vaePick.isEmpty ? vae.selected : vaePick) {
                Text(c.detail)
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
                    .fixedSize(horizontal: false, vertical: true)
                if !c.credit.isEmpty {
                    Text(c.credit)
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.Palette.muted)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
                if let vaeNote {
                    Text(vaeNote).font(Theme.Fonts.meta).foregroundStyle(Theme.Palette.violet)
                        .fixedSize(horizontal: false, vertical: true)
                } else if !c.installed {
                    Text("Not on this Mac yet: \(Fmt.gb(c.downloadBytes)) to download.")
                        .font(Theme.Fonts.meta).foregroundStyle(Theme.Palette.violet)
                }
            }
            ForEach(vae.choices.filter { $0.id != (vaePick.isEmpty ? vae.selected : vaePick) && !$0.installed }) { c in
                Text("Switching to \(c.label.lowercased()) downloads it (\(Fmt.gb(c.downloadBytes))). Both stay on this Mac.")
                    .font(Theme.Fonts.meta)
                    .foregroundStyle(Theme.Palette.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func applyVAE(_ id: String) {
        vaeBusy = true
        vaeNote = nil
        error = nil
        Task { @MainActor in
            defer { vaeBusy = false }
            do {
                let o = try await store.setVAE(model.id, id)
                if let v = o.vae { options?.vae = v }
                if let c = o.vae?.choice(id) {
                    vaeNote = o.downloadStarted
                        ? "Downloading the \(c.name) (\(Fmt.gb(c.downloadBytes))). Until it is here, pictures use the decoder already on this Mac. Progress shows in the Models list."
                        : (c.installed ? "New pictures use the \(c.name)." : nil)
                }
            } catch {
                self.error = error.localizedDescription
                vaePick = options?.vae?.selected ?? ""
            }
        }
    }

    private func note(_ text: String, color: Color = Theme.Palette.ink2) -> some View {
        Text(text)
            .font(Theme.Fonts.row)
            .foregroundStyle(color)
            .fixedSize(horizontal: false, vertical: true)
            .textSelection(.enabled)
    }

    private func adopt(_ o: RequestOptions) {
        options = o
        vaePick = o.vae?.selected ?? ""
        draft = RequestDraft(o.defaults, options: o)
        estimate = o.estimate
        phase = .ready
    }

    private func load() async {
        do {
            if let o = try await APIClient.current().requestOptions(model: model.id) {
                adopt(o)
            } else {
                phase = .unsupported
            }
        } catch {
            phase = .failed(error.localizedDescription)
        }
    }

    private func refreshEstimate() async {
        guard let options, options.editable else { return }
        if draft == RequestDraft(options.defaults, options: options), let e = options.estimate {
            estimate = e
            return
        }
        try? await Task.sleep(for: .milliseconds(300))
        guard !Task.isCancelled else { return }
        if let e = try? await APIClient.current().estimate(model: model.id, values: draft.values), !Task.isCancelled {
            estimate = e
        }
    }

    /// Saves the values that differ from this Mac's defaults, plus the ones already saved (so a value set back
    /// by hand is stored as typed).
    private func save() {
        guard let options else { return }
        if let problem = draft.problem {
            error = problem
            return
        }
        let v = draft.values, mac = options.macDefaults, mine = options.userDefaults
        var body = RequestValues()
        if v.width != mac.width || v.height != mac.height || mine.width != nil || mine.height != nil {
            body.width = v.width
            body.height = v.height
        }
        if v.frames != mac.frames || mine.frames != nil { body.frames = v.frames }
        if v.steps != mac.steps || mine.steps != nil { body.steps = v.steps }
        if v.guidance != mac.guidance || mine.guidance != nil { body.guidance = v.guidance }
        if v.shift != mac.shift || mine.shift != nil { body.shift = v.shift }
        if v.audioGuidance != mac.audioGuidance || mine.audioGuidance != nil { body.audioGuidance = v.audioGuidance }
        if v.vaeTile != mac.vaeTile || mine.vaeTile != nil { body.vaeTile = v.vaeTile }
        guard !body.isEmpty else {
            onDone()
            return
        }
        run({ try await APIClient.current().saveDefaults(model: model.id, values: body) }, closes: true)
    }

    private func reset() {
        run({ try await APIClient.current().resetDefaults(model: model.id) }, closes: false)
    }

    private func run(_ call: @escaping () async throws -> RequestOptions, closes: Bool) {
        busy = true
        error = nil
        Task { @MainActor in
            defer { busy = false }
            do {
                let o = try await call()
                if closes { onDone() } else { adopt(o) }
            } catch {
                self.error = error.localizedDescription
            }
        }
    }
}
