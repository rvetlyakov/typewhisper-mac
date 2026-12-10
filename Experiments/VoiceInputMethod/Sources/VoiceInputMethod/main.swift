import AppKit
import Carbon
import InputMethodKit
import VoiceComposition

@objc(TypeWhisperVoiceProbeController)
final class VoiceProbeController: IMKInputController {
    private static let revisions = ["The quick", "The quick brown fox", "The quick brown fox jumps."]
    private static let implicitRange = NSRange(location: NSNotFound, length: 0)

    private var composition = VoiceComposition()
    private var revision = 0
    private var anchor: Int?
    private var originalClient: AnyObject?

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event, event.type == .keyDown, let client = sender as? IMKTextInput else {
            return false
        }
        let modifiers = event.modifierFlags.intersection([.command, .control, .option, .shift])
        let fixtureChord: NSEvent.ModifierFlags = [.control, .shift]
        let advances = modifiers == fixtureChord && event.keyCode == kVK_F8
        let commits = modifiers == fixtureChord && event.keyCode == kVK_F9
        guard advances || composition.isComposing else { return false }
        guard !IsSecureEventInputEnabled() else {
            discard(client: nil)
            return false
        }

        if advances {
            guard !event.isARepeat else { return true }
            let selection = client.selectedRange()
            guard selection.location != NSNotFound, selection.length == 0 else {
                discard(client: client)
                return false
            }
            if composition.isComposing {
                guard let range = ownedRange(in: client),
                      selection.location == NSMaxRange(range) else {
                    discard(client: client)
                    return true
                }
            } else {
                let marked = client.markedRange()
                guard marked.location == NSNotFound || marked.length == 0 else { return false }
                anchor = selection.location
                originalClient = client as AnyObject
            }
            apply(composition.update(Self.revisions[revision], allowed: true), to: client)
            revision = min(revision + 1, Self.revisions.count - 1)
            return true
        }

        if commits {
            let selection = client.selectedRange()
            if let range = ownedRange(in: client),
               selection.length == 0, selection.location == NSMaxRange(range) {
                apply(composition.commit(allowed: true), to: client)
                resetAnchor()
            } else {
                discard(client: client)
            }
            return true
        }

        let hadDraft = composition.isComposing
        // Never reinterpret ordinary typing as dictation or move unfinished text elsewhere.
        discard(client: client)
        return hadDraft && event.keyCode == kVK_Escape
    }

    override func deactivateServer(_ sender: Any!) {
        discard(client: sender as? IMKTextInput)
    }

    override func commitComposition(_ sender: Any!) {
        // macOS may call this on a caret move or focus change. The probe only
        // commits through its explicit shortcut, not from a system callback.
        discard(client: sender as? IMKTextInput)
    }

    private func discard(client: IMKTextInput?) {
        let ownedRange = client.flatMap { self.ownedRange(in: $0) }
        let operation = composition.cancel()
        resetAnchor()
        // Never send an empty replacement to a new selection or a secure client.
        if let client, let ownedRange {
            apply(operation, to: client, replacementRange: ownedRange)
        }
    }

    private func resetAnchor() {
        revision = 0
        anchor = nil
        originalClient = nil
    }

    private func ownedRange(in client: IMKTextInput) -> NSRange? {
        guard !IsSecureEventInputEnabled(),
              let originalClient, (client as AnyObject) === originalClient,
              let anchor, let count = composition.draftUTF16Length else { return nil }
        let range = client.markedRange()
        guard range.location == anchor, range.length == count else { return nil }
        let text = client.attributedSubstring(from: range)?.string
        return composition.ownsDraft(markedText: text, at: range.location, expectedOffset: anchor) ? range : nil
    }

    private func apply(
        _ operation: VoiceComposition.Operation,
        to client: IMKTextInput,
        replacementRange: NSRange = VoiceProbeController.implicitRange
    ) {
        operation.deliver(
            mark: { text, caret in
                client.setMarkedText(
                    text,
                    selectionRange: NSRange(location: caret, length: 0),
                    replacementRange: replacementRange
                )
            },
            insert: { client.insertText($0, replacementRange: replacementRange) }
        )
    }
}

let bundle = Bundle.main
guard let className = bundle.object(forInfoDictionaryKey: "InputMethodServerControllerClass") as? String,
      NSClassFromString(className) === VoiceProbeController.self else {
    fatalError("Input source metadata does not resolve its controller class.")
}
if CommandLine.arguments.dropFirst() == ["--check-bundle"] {
    print("InputMethodKit controller: \(className)")
    exit(0)
}
guard let identifier = bundle.bundleIdentifier,
      let connectionName = bundle.object(forInfoDictionaryKey: "InputMethodConnectionName") as? String,
      let server = IMKServer(name: connectionName, bundleIdentifier: identifier) else {
    fatalError("Run the input-method executable from its built application bundle.")
}

// Keep the framework server alive for the lifetime of the input service.
withExtendedLifetime(server) {
    NSApplication.shared.run()
}
