import AppKit
import SwiftUI

/// First-run set-up: shown on the Models page while the only thing to run is the test model.
struct SetupCard: View {
    @EnvironmentObject private var store: EngineStore

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s4) {
            VStack(alignment: .leading, spacing: Theme.Space.s1) {
                Text("Set up Shuttrr")
                    .font(Theme.Fonts.title)
                    .foregroundStyle(Theme.Palette.ink)
                Text("Download a model to make your first video. It is saved on this Mac and nothing is uploaded.")
                    .font(Theme.Fonts.row)
                    .foregroundStyle(Theme.Palette.ink2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            SectionedModelList(models: store.catalog)
        }
        .padding(Theme.Space.s5)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: Theme.Radius.card, style: .continuous).fill(Theme.Palette.white))
        .overlay(RoundedRectangle(cornerRadius: Theme.Radius.card, style: .continuous)
            .strokeBorder(Theme.Palette.lineStrong, lineWidth: Theme.Metric.hairline))
    }
}

/// Catalog models in three headed sections: Recommended, Fits but barely, Doesn't fit this Mac. Empty sections are
/// hidden; Doesn't fit starts folded, with a count.
struct SectionedModelList: View {
    let models: [CatalogModel]
    /// Testing: SHUTTER_SHOW_NOFIT=1 opens the Doesn't fit section, for screenshots.
    @ViewState private var showNoFit = ProcessInfo.processInfo.environment["SHUTTER_SHOW_NOFIT"] != nil
    /// The package chosen per group (default: the one recommended for this Mac).
    @ViewState private var chosen: [String: String] = [:]

    /// Packages of one model, in catalog order.
    private func members(_ key: String) -> [CatalogModel] { models.filter { $0.groupKey == key } }

    /// One row per group: the chosen package (or the installed one, or the recommended one).
    private var cards: [CatalogModel] {
        var seen = Set<String>()
        var out: [CatalogModel] = []
        for m in models where !seen.contains(m.groupKey) {
            seen.insert(m.groupKey)
            let all = members(m.groupKey)
            let pick = all.first { $0.id == chosen[m.groupKey] } ?? all.first { $0.installed }
                ?? all.first { $0.variantPick } ?? m
            out.append(pick)
        }
        return out
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s5) {
            ForEach(FitSection.allCases) { section in
                let rows = cards.filter { FitSection.of($0) == section }
                if !rows.isEmpty {
                    VStack(alignment: .leading, spacing: Theme.Space.s2) {
                        if section == .noFit {
                            Button {
                                withAnimation(Motion.smooth) { showNoFit.toggle() }
                            } label: {
                                HStack(spacing: Theme.Space.s1) {
                                    Image(systemName: "chevron.right")
                                        .font(.system(size: 10, weight: .semibold))
                                        .rotationEffect(.degrees(showNoFit ? 90 : 0))
                                    Text("\(section.title) (\(rows.count))")
                                        .font(Theme.Fonts.metaSemibold)
                                }
                                .foregroundStyle(Theme.Palette.muted)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        } else {
                            Text(section.title)
                                .font(Theme.Fonts.metaSemibold)
                                .foregroundStyle(section == .recommended ? Theme.Palette.ink : Theme.Palette.ink2)
                        }
                        if section != .noFit || showNoFit {
                            ForEach(rows) { m in
                                let all = members(m.groupKey)
                                VStack(alignment: .leading, spacing: Theme.Space.s1) {
                                    ModelDownloadRow(model: m)
                                    if all.count > 1 {
                                        VariantPicker(variants: all, selected: m.id) { chosen[m.groupKey] = $0 }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The packages of one model (e.g. 4-bit and bf16): every one selectable, the one for this Mac badged and
/// preselected, each with its size and a one-line why.
struct VariantPicker: View {
    let variants: [CatalogModel]
    let selected: String
    let choose: (String) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(variants) { v in
                Button { withAnimation(Motion.smooth) { choose(v.id) } } label: {
                    HStack(alignment: .firstTextBaseline, spacing: Theme.Space.s2) {
                        Image(systemName: v.id == selected ? "largecircle.fill.circle" : "circle")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(v.id == selected ? Theme.Palette.ink : Theme.Palette.muted)
                        VStack(alignment: .leading, spacing: 1) {
                            HStack(spacing: Theme.Space.s2) {
                                Text(v.variantLabel.isEmpty ? v.name : v.variantLabel)
                                    .font(v.id == selected ? Theme.Fonts.rowMedium : Theme.Fonts.row)
                                    .foregroundStyle(Theme.Palette.ink)
                                Text(Fmt.gb(v.sizeBytes))
                                    .font(Theme.Fonts.mono)
                                    .foregroundStyle(Theme.Palette.muted)
                                if v.variantPick {
                                    Text("Recommended for this Mac")
                                        .font(Theme.Fonts.metaSemibold)
                                        .foregroundStyle(Theme.Palette.good)
                                        .padding(.horizontal, 6).padding(.vertical, 1)
                                        .background(Capsule().fill(Theme.Palette.good.opacity(0.12)))
                                }
                                if v.installed {
                                    Text("Installed").font(Theme.Fonts.meta).foregroundStyle(Theme.Palette.ink2)
                                }
                            }
                            if !v.variantReason.isEmpty {
                                Text(v.variantReason)
                                    .font(Theme.Fonts.meta)
                                    .foregroundStyle(Theme.Palette.ink2)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, Theme.Space.s3)
                    .padding(.vertical, 5)
                    .background(RoundedRectangle(cornerRadius: Theme.Radius.control, style: .continuous)
                        .fill(v.id == selected ? Theme.Palette.white.opacity(0.9) : Color.clear))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(v.id == selected ? .isSelected : [])
            }
        }
        .padding(.leading, Theme.Space.s4)
    }
}

/// One downloadable model, at most three short lines under the name: what it is, the download size, and (only when
/// it does not sit comfortably) why. Everything else is behind Details.
struct ModelDownloadRow: View {
    @EnvironmentObject private var store: EngineStore
    @EnvironmentObject private var engine: EngineProcess
    let model: CatalogModel
    @ViewState private var showDetails = false

    private var pending: Bool { store.catalogPending.contains(model.id) }
    private var state: String { model.download?.state ?? "" }
    private var remaining: Int { max(0, model.sizeBytes - (model.download?.doneBytes ?? 0)) }
    private var diskShort: Bool {
        guard !model.installed && !model.isDownloading && !model.fit.isNoFit else { return false }
        if !model.disk.label.isEmpty { return !model.disk.ok }
        return model.freeBytes > 0 && model.freeBytes < remaining
    }
    private var noFit: Bool { model.fit.isNoFit }
    private var downloadTitle: String {
        if model.onDisk != nil { return "Use Files on This Mac" }
        return state.isEmpty || state == "done" ? "Download" : "Resume"
    }

    var body: some View {
        HStack(alignment: .top, spacing: Theme.Space.s4) {
            VStack(alignment: .leading, spacing: Theme.Space.s1) {
                HStack(spacing: Theme.Space.s2) {
                    Text(model.name)
                        .font(Theme.Fonts.rowMedium)
                        .foregroundStyle(Theme.Palette.ink)
                        .lineLimit(1)
                        .truncationMode(.tail)
                        .help(model.name)
                    detailsButton
                }
                Text(model.summary)
                    .font(Theme.Fonts.row)
                    .foregroundStyle(Theme.Palette.ink2)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
                    .help(model.summary)
                meta
                status
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            action
        }
        .padding(.horizontal, Theme.Space.s5)
        .padding(.vertical, Theme.Space.s3)
        .background(RoundedRectangle(cornerRadius: Theme.Radius.control + 2, style: .continuous)
            .fill(Theme.Palette.white.opacity(noFit ? 0.35 : 0.8)))
        .overlay(RoundedRectangle(cornerRadius: Theme.Radius.control + 2, style: .continuous)
            .strokeBorder(Theme.Palette.line, lineWidth: Theme.Metric.hairline))
        .opacity(noFit && !model.installed ? 0.6 : 1)
        .animation(Motion.smooth, value: state)
    }

    /// "7.3 GB download", or the disk warning.
    @ViewBuilder private var meta: some View {
        if let d = model.onDisk, !model.installed {
            Text("Already on this Mac")
                .font(Theme.Fonts.meta)
                .foregroundStyle(Theme.Palette.good)
                .lineLimit(1)
                .help(d.dir)
        } else if diskShort {
            line("Not enough free disk", danger: true)
                .help(model.disk.label)
        } else if !model.installed && !model.isDownloading {
            Text("\(Fmt.gb(model.sizeBytes)) download")
                .font(Theme.Fonts.meta)
                .foregroundStyle(Theme.Palette.muted)
                .lineLimit(1)
        }
    }

    @ViewBuilder private var status: some View {
        if !model.installed && !model.available && !model.availabilityNote.isEmpty {
            line(model.availabilityNote)
        } else if model.installed && store.catalogRestartNeeded {
            line("Downloaded. Restart the engine to use it.")
        } else if model.installed {
            line("Installed and ready.")
        } else if let d = model.download, d.isRunning {
            ProgressLine(value: d.fraction, width: nil, height: Theme.Metric.progressHeightWide)
                .padding(.vertical, Theme.Space.s1)
            line("\(Fmt.gb(d.doneBytes)) of \(Fmt.gb(d.totalBytes > 0 ? d.totalBytes : model.sizeBytes)) · \(Fmt.percent(d.fraction))")
        } else if state == "failed" {
            line((model.download?.error ?? "").isEmpty ? "The download failed." : model.download?.error ?? "",
                 danger: true)
        } else if state == "stopped" || state == "cancelled" {
            line("Stopped at \(Fmt.gb(model.download?.doneBytes ?? 0)). Resume carries on.")
        } else if !model.fit.isRecommended && !model.fit.reason.isEmpty {
            line(model.fit.reason, danger: noFit)
        }
    }

    private var detailsButton: some View {
        Button { showDetails.toggle() } label: {
            Image(systemName: "info.circle")
                .font(.system(size: 12))
                .foregroundStyle(Theme.Palette.muted)
        }
        .buttonStyle(.plain)
        .help("Details")
        .popover(isPresented: $showDetails, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: Theme.Space.s2) {
                Text(model.name).font(Theme.Fonts.rowMedium)
                ForEach(detailLines, id: \.self) { t in
                    Text(t)
                        .font(Theme.Fonts.meta)
                        .foregroundStyle(Theme.Palette.ink2)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(Theme.Space.s4)
            .frame(width: 340, alignment: .leading)
        }
    }

    private var detailLines: [String] {
        var out: [String] = []
        if !model.fit.reason.isEmpty { out.append(model.fit.reason) }
        if !model.makes.isEmpty { out.append(model.makes + ".") }
        if !model.memory.isEmpty { out.append(model.memory) }
        out.append("\(Fmt.gb(model.sizeBytes)) download from Hugging Face (disk space, not memory). "
                   + "\(Fmt.gb(model.freeBytes)) free on this Mac.")
        out.append(contentsOf: model.notes)
        return out
    }

    @ViewBuilder private var action: some View {
        if model.installed && store.catalogRestartNeeded {
            if engine.isRunning && !store.hasActiveJob {
                Button("Restart Engine") { restartEngine() }
                    .buttonStyle(.kit(.ink))
            }
        } else if model.installed {
            Button("View in Finder") {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: model.dir)])
            }
            .buttonStyle(.kit(.line))
        } else if model.isDownloading {
            Button("Stop") { store.stopDownload(model.id) }
                .buttonStyle(.kit(.line))
                .disabled(pending)
        } else if !model.available {
            Text("Coming soon")
                .font(Theme.Fonts.metaSemibold)
                .foregroundStyle(Theme.Palette.muted)
                .help(model.availabilityNote)
        } else if !noFit {
            Button(pending ? "Starting…" : downloadTitle) {
                store.startDownload(model.id)
            }
            .buttonStyle(.kit(.ink))
            .disabled(pending || (diskShort && model.onDisk == nil) || !store.connection.isConnected)
            .help(model.onDisk.map { "Already on this Mac at \($0.dir). Nothing is downloaded." } ?? "")
        }
    }

    private func line(_ text: String, danger: Bool = false) -> some View {
        Text(text)
            .font(Theme.Fonts.meta)
            .foregroundStyle(danger ? Theme.Palette.danger : Theme.Palette.ink2)
            .lineLimit(2)
            .fixedSize(horizontal: false, vertical: true)
            .help(text)
    }

    private func restartEngine() {
        engine.stop()
        Task { @MainActor in
            for _ in 0..<60 where engine.isRunning {
                try? await Task.sleep(nanoseconds: 250_000_000)
            }
            engine.start()
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            store.refreshNow()
        }
    }
}
