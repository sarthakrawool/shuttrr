import AppKit
import SwiftUI

/// "Follow the dev" pill at the bottom of the sidebar: the dev's photo in a tiny circle and one line of text, on a
/// soft violet-to-amber wash (the brand colours, kept pale so it never pulls focus from the work). Opens the dev's
/// X profile for Shuttrr updates.
struct FollowDevPill: View {
    static let profileURL = URL(string: "https://x.com/sarthakcore")!
    static let handle = "@sarthakcore"

    /// The dev's own photo (from sarthakrawool.com, cropped to the face, colours untouched). Shipped in Resources/Brand.
    static let avatar: NSImage? = {
        guard let url = Brand.resourceDirectory?.appendingPathComponent("follow-dev-avatar.png") else { return nil }
        return NSImage(contentsOf: url)
    }()

    @ViewState private var hovering = false

    var body: some View {
        Button {
            NSWorkspace.shared.open(Self.profileURL)
        } label: {
            HStack(spacing: Theme.Space.s2) {
                avatarView
                Text("Follow the dev")
                    .font(Theme.Fonts.metaSemibold)
                    .foregroundStyle(Theme.Palette.ink)
                    .lineLimit(1)
                Spacer(minLength: Theme.Space.s1)
                Image(systemName: "arrow.up.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(Theme.Palette.ink2)
                    .opacity(hovering ? 1 : 0.55)
            }
            .padding(.leading, 3)
            .padding(.trailing, Theme.Space.s3)
            .frame(height: 28)
            .background {
                Capsule().fill(LinearGradient(
                    colors: [Theme.Palette.violetSoft.opacity(hovering ? 0.95 : 0.7),
                             Theme.Palette.amberSoft.opacity(hovering ? 0.95 : 0.7)],
                    startPoint: .leading, endPoint: .trailing))
            }
            .overlay {
                Capsule().strokeBorder(Theme.Palette.violet.opacity(hovering ? 0.45 : 0.25),
                                       lineWidth: Theme.Metric.hairline)
            }
            .contentShape(Capsule())
            .animation(Motion.quick, value: hovering)
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .help("Follow \(Self.handle) on X for Shuttrr updates")
        .accessibilityLabel("Follow the dev, \(Self.handle) on X")
        .accessibilityAddTraits(.isLink)
    }

    @ViewBuilder private var avatarView: some View {
        Group {
            if let img = Self.avatar {
                Image(nsImage: img).resizable().interpolation(.high).aspectRatio(contentMode: .fill)
            } else {
                Image(systemName: "person.crop.circle.fill").resizable().foregroundStyle(Theme.Palette.violet)
            }
        }
        .frame(width: 22, height: 22)
        .clipShape(Circle())
        .overlay(Circle().strokeBorder(Color.white.opacity(0.9), lineWidth: 1.5))
        .accessibilityHidden(true)
    }
}
