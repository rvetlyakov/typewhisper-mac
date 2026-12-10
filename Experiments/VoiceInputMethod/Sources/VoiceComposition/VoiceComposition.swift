public struct VoiceComposition {
    public enum Operation: Equatable {
        case none, mark(String), commit(String), discard
    }

    private var draft: String?
    public var isComposing: Bool { draft != nil }
    public var draftUTF16Length: Int? { draft?.utf16.count }

    public init() {}

    public mutating func update(_ text: String, allowed: Bool) -> Operation {
        guard allowed, !text.isEmpty else { return cancel() }
        guard draft != text else { return .none }
        draft = text
        return .mark(text)
    }

    public mutating func commit(allowed: Bool) -> Operation {
        guard allowed else { return cancel() }
        guard let draft else { return .none }
        self.draft = nil
        return .commit(draft)
    }

    public mutating func cancel() -> Operation {
        guard draft != nil else { return .none }
        draft = nil
        return .discard
    }
}

extension VoiceComposition.Operation {
    public func deliver(
        mark: (_ text: String, _ caretUTF16: Int) -> Void,
        insert: (_ text: String) -> Void
    ) {
        switch self {
        case .none:
            break
        case .mark(let text):
            mark(text, text.utf16.count)
        case .commit(let text):
            insert(text)
        case .discard:
            mark("", 0)
        }
    }
}

extension VoiceComposition {
    public func ownsDraft(markedText: String?, at offset: Int, expectedOffset: Int) -> Bool {
        guard let draft, let markedText else { return false }
        return offset == expectedOffset && draft == markedText
    }
}
