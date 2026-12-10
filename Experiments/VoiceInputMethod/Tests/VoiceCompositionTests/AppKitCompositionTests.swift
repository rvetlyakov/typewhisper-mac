import AppKit
import Testing
import VoiceComposition

@MainActor
struct AppKitCompositionTests {
    @Test func aNativeEditorRevisesOneMarkedRangeAndCommitsOnce() {
        let view = editor()
        var state = VoiceComposition()
        deliver(state.update("Good", allowed: true), to: view)
        #expect(view.string == "Before Good after")
        #expect(view.hasMarkedText())
        deliver(state.update("Good morning 🌤️", allowed: true), to: view)
        #expect(view.string == "Before Good morning 🌤️ after")
        #expect(view.selectedRange().location == "Before Good morning 🌤️".utf16.count)
        deliver(state.commit(allowed: true), to: view)
        deliver(state.commit(allowed: true), to: view)
        #expect(view.string == "Before Good morning 🌤️ after")
        #expect(!view.hasMarkedText())
    }

    @Test func aNativeEditorCancelsWithoutDeletingSurroundingText() {
        let view = editor()
        var state = VoiceComposition()
        deliver(state.update("Draft", allowed: true), to: view)
        #expect(view.hasMarkedText())
        deliver(state.cancel(), to: view)
        #expect(view.string == "Before  after")
        #expect(!view.hasMarkedText())
    }

    private func editor() -> NSTextView {
        _ = NSApplication.shared
        let view = NSTextView(frame: NSRect(x: 0, y: 0, width: 300, height: 100))
        view.string = "Before  after"
        view.setSelectedRange(NSRange(location: 7, length: 0))
        return view
    }

    private func deliver(_ operation: VoiceComposition.Operation, to view: NSTextView) {
        let range = NSRange(location: NSNotFound, length: 0)
        operation.deliver(
            mark: { text, caret in
                view.setMarkedText(text, selectedRange: NSRange(location: caret, length: 0), replacementRange: range)
            },
            insert: { view.insertText($0, replacementRange: range) }
        )
    }
}
