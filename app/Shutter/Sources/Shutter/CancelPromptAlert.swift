import AppKit

/// The question shown before a request is cancelled. App-modal so it works from both the
/// dashboard and the menu bar panel (the panel is too small for a sheet). The first button is
/// "Keep Running", so Return and a stray click do not cancel anything.
enum CancelPromptAlert {
    @MainActor
    static func confirm(_ prompt: CancelPrompt) -> Bool {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = prompt.heading
        alert.informativeText = prompt.message
        alert.addButton(withTitle: prompt.keepTitle)
        alert.addButton(withTitle: prompt.confirmTitle)
        if #available(macOS 11.0, *) {
            alert.buttons[1].hasDestructiveAction = true
        }
        NSApp.activate(ignoringOtherApps: true)
        return alert.runModal() == .alertSecondButtonReturn
    }
}
