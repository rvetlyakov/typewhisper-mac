#if !APPSTORE
import AppKit
import ApplicationServices

/// Activates the same menu extra Apple documents for invoking Siri. This is deliberately
/// best effort: the public AX API does not promise a particular Siri interface or input mode.
enum SiriMenuButton {
    private static let hosts = [
        "com.apple.systemuiserver": "/System/Library/CoreServices/SystemUIServer.app",
        "com.apple.controlcenter": "/System/Library/CoreServices/ControlCenter.app",
    ]
    private static let queue = DispatchQueue(label: "com.typewhisper.siri-menu", qos: .userInitiated)

    // AXUIElement is immutable in our code; AX calls are performed on the serial queue.
    private struct Target: @unchecked Sendable { let element: AXUIElement }

    static func activateIfAvailable(whileAllowed: @escaping @MainActor @Sendable () -> Bool) {
        queue.async {
            guard let target = findMenuButton() else { return }
            // Lookup can take long enough for a new press, a recording or a
            // configuration change. Recheck immediately before the single AXPress.
            guard DispatchQueue.main.sync(execute: { whileAllowed() }) else { return }
            // Do not retry: a timeout can also mean Siri acted but did not reply.
            _ = AXUIElementPerformAction(target.element, kAXPressAction as CFString)
        }
    }

    /// The brand name is the same in English, German, Spanish, Japanese, Russian,
    /// and Chinese. Some system versions have no AXIdentifier at all.
    static func matchesMenuItem(role: String?, title: String?, description: String?, actions: [String]) -> Bool {
        guard role == kAXMenuBarItemRole, actions.contains(kAXPressAction) else { return false }
        let names = [title, description].compactMap { $0 }.filter { !$0.isEmpty }
        return names.contains("Siri") // Exact; never match a "Siri Shortcuts" menu.
    }

    static func isSystemHost(id: String?, path: String?) -> Bool {
        guard let id, let path else { return false }
        return hosts[id] == path
    }

    /// Some menu extras are hosted by SystemUIServer but expose a remote AX owner.
    /// Only the system Siri process is a valid remote owner for this one.
    static func isSiriProcess(id: String?, path: String?) -> Bool {
        id == "com.apple.Siri" && path == "/System/Library/CoreServices/Siri.app"
    }

    private static func findMenuButton() -> Target? {
        // Do not request permission on a key press, inspect unrelated applications,
        // alter the user's menu bar, or launch an app as a fallback.
        guard AXIsProcessTrusted() else { return nil }
        var found: Target?
        for id in hosts.keys {
            for host in NSRunningApplication.runningApplications(withBundleIdentifier: id) {
                guard isSystemHost(id: host.bundleIdentifier, path: host.bundleURL?.standardizedFileURL.path) else { continue }
                let application = AXUIElementCreateApplication(host.processIdentifier)
                AXUIElementSetMessagingTimeout(application, 0.15)
                guard let extra = attribute(application, kAXExtrasMenuBarAttribute),
                      CFGetTypeID(extra) == AXUIElementGetTypeID() else { continue }
                let menu = unsafeDowncast(extra, to: AXUIElement.self)
                guard let children = attribute(menu, kAXChildrenAttribute) as? [AXUIElement] else { continue }
                for child in children {
                    guard attribute(child, kAXRoleAttribute) as? String == kAXMenuBarItemRole else { continue }
                    let title = attribute(child, kAXTitleAttribute) as? String
                    let description = attribute(child, kAXDescriptionAttribute) as? String
                    guard title == "Siri" || description == "Siri" else { continue }
                    var pid: pid_t = 0
                    guard AXUIElementGetPid(child, &pid) == .success else { continue }
                    if pid != host.processIdentifier {
                        guard let owner = NSRunningApplication(processIdentifier: pid),
                              isSiriProcess(id: owner.bundleIdentifier, path: owner.bundleURL?.standardizedFileURL.path) else { continue }
                    }
                    var actions: CFArray?
                    guard AXUIElementCopyActionNames(child, &actions) == .success,
                          matchesMenuItem(role: kAXMenuBarItemRole, title: title, description: description,
                                          actions: actions as? [String] ?? []) else { continue }
                    // If the system reports two distinct matching menu items, do not guess.
                    if let found, !CFEqual(found.element, child) { return nil }
                    AXUIElementSetMessagingTimeout(child, 0.15)
                    found = Target(element: child)
                }
            }
        }
        return found
    }

    private static func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var result: CFTypeRef?
        return AXUIElementCopyAttributeValue(element, name as CFString, &result) == .success ? result : nil
    }
}
#endif
