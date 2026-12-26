import AppKit

/// The question shown before request history is deleted. App-modal, like the cancel
/// confirmation, so it works from any window. The first button is "Keep History", so
/// Return and a stray click do not delete anything.
enum HistoryDeleteAlert {
    @MainActor
    static func confirm(_ prompt: HistoryDeletePrompt) -> Bool {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = prompt.heading
        alert.informativeText = prompt.message
        alert.addButton(withTitle: prompt.cancelTitle)
        alert.addButton(withTitle: prompt.confirmTitle)
        if #available(macOS 11.0, *) {
            alert.buttons[1].hasDestructiveAction = true
        }
        NSApp.activate(ignoringOtherApps: true)
        return alert.runModal() == .alertSecondButtonReturn
    }
}
