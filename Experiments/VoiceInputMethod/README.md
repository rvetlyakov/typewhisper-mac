# TypeWhisper Voice Probe

An isolated InputMethodKit experiment, not part of either TypeWhisper edition.
It has no microphone, network, clipboard, accessibility, or GigaAM dependency.
It accepts only three fixed text revisions through its test shortcuts.

```sh
swift test --package-path Experiments/VoiceInputMethod
Experiments/VoiceInputMethod/build-probe.sh
```

The build only stages a bundle in this experiment's build directory. It does
not install, select, or register an input source. To build for a real
installation, set `VOICE_PROBE_SIGNING_IDENTITY` to an available Developer ID
Application identity, then notarize and staple the bundle through the
developer's usual Apple workflow. Keep the experiment's bundle identity
distinct from anything that ships. An ad-hoc signature is for local compile
and bundle checks only. On the tested macOS 27.2.1 machine, registration returned
success for the ad-hoc bundle, but neither the Text Input Source API nor
Keyboard settings listed it. The exact rejection reason was not exposed.
[VietTelex's investigation](https://github.com/ptrinh/VietTelex/blob/main/docs/MACOS_IME_NOTES.md)
reports a similar failure with unnotarized input methods. Do not disable system
security or write directly to system input-source preferences.

## Disposable field test

1. On a test Mac, copy the approved build to your user Library's Input Methods
   directory. Add it under System Settings > Keyboard > Input Sources and
   select **TypeWhisper Voice Probe**. If missing, stop and diagnose
   registration first; a session refresh may be needed after installation.
2. In a disposable TextEdit document, press Control-Shift-F8 three times
   (use Fn if necessary for F8). Expect one marked phrase that grows in place,
   not three separate copies. Control-Shift-F9 commits it. Pressing the commit
   shortcut again must not add another copy.
3. Start again and press Escape. The draft must disappear without altering
   surrounding text. Check that regular typing still works. Move to a second
   disposable field and check that switching does not copy the draft.
4. Repeat in a local Safari text area, then in unsent fields in Codex and
   Telegram. Do not send messages. For password fields, verify the probe never
   starts a composition. Record per-field results instead of assuming one app
   represents another app.
5. Switch back to your prior input source and remove the test source from
   Keyboard settings and the Input Methods directory.

The AppKit tests use a real NSTextView but do not validate cross-process
InputMethodKit behavior. The probe does not consume GigaAM snapshots; host
integration is gated on a real input-source smoke test.
