import Testing
import VoiceComposition

struct VoiceCompositionTests {
    @Test func revisionsReplaceTheDraftAndCommitOnlyOnce() {
        var state = VoiceComposition()
        #expect(state.update("Good", allowed: true) == .mark("Good"))
        #expect(state.update("Good morning", allowed: true) == .mark("Good morning"))
        #expect(state.update("Good morning", allowed: true) == .none)
        #expect(state.commit(allowed: true) == .commit("Good morning"))
        #expect(state.commit(allowed: true) == .none)
    }

    @Test func cancelDoesNotCommitOrCarryTextToTheNextClient() {
        var state = VoiceComposition()
        _ = state.update("Old field", allowed: true)
        #expect(state.cancel() == .discard)
        #expect(state.cancel() == .none)
        #expect(state.commit(allowed: true) == .none)
        #expect(state.update("New field", allowed: true) == .mark("New field"))
    }

    @Test func secureInputDoesNotStartOrKeepAComposition() {
        var state = VoiceComposition()
        #expect(state.update("Not allowed", allowed: false) == .none)
        _ = state.update("Existing draft", allowed: true)
        #expect(state.update("Do not write", allowed: false) == .discard)
        #expect(state.commit(allowed: true) == .none)
        _ = state.update("New draft", allowed: true)
        #expect(state.commit(allowed: false) == .discard)
        #expect(state.commit(allowed: true) == .none)
    }
    @Test func aReplacedOrMovedMarkedRangeIsNotOursToErase() {
        var state = VoiceComposition()
        _ = state.update("Owned", allowed: true)
        #expect(state.ownsDraft(markedText: "Owned", at: 4, expectedOffset: 4))
        #expect(!state.ownsDraft(markedText: "Someone else's text", at: 4, expectedOffset: 4))
        #expect(!state.ownsDraft(markedText: "Owned", at: 12, expectedOffset: 4))
        #expect(!state.ownsDraft(markedText: nil, at: 4, expectedOffset: 4))
        _ = state.cancel()
        #expect(!state.ownsDraft(markedText: "Owned", at: 4, expectedOffset: 4))
    }
}
