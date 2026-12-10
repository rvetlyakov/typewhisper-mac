# Native input compatibility plan

1. Test the composition reducer first: replacement, single commit, cancel,
   nonsecure checks and client loss. Run `swift test --package-path Experiments/VoiceInputMethod`
   before and after the implementation.
2. Build the InputMethodKit executable as its own signed development bundle.
   Check Swift 6, bundle metadata and signing; leave app release targets unchanged.
3. Exercise the reducer through a native AppKit text client and a real macOS
   input source selected by the tester. Check TextEdit and Safari first, then
   Codex and Telegram in disposable fields, with no send or keyboard shortcut
   side effects. Capture English evidence from the test window only.
4. Proceed to host integration only once the real clients prove the prototype:
   agree the opt-in and lifecycle, constrain the transport to the local user,
   test acknowledged commit and duplicate prevention, then verify both editions.
