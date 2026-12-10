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
and bundle checks only. The build script does not upload anything to Apple.

### Registration troubleshooting

The probe bundle id follows the conventional `inputmethod` form, with a
separate selectable `.en` mode and a matching IMK connection name. On the
tested macOS 27.2.1 machine the original bundle, without these fields, did
not enumerate. With the new metadata, both a locally signed ad-hoc build and
a separate Apple Development-signed build enumerated. The mode advertised
itself as enabled and selectable, but selection returned `paramErr (-50)`,
and Keyboard settings did not offer the source. The existing ABC layout
was still present. Registration status `0` is not proof of activation.

To collect the inventory without changing the selected input source:

```sh
swift Experiments/VoiceInputMethod/check-source.swift \
  "$HOME/Library/Input Methods/TypeWhisper Voice Probe.app"
```

Add `--register` only if you intend to ask macOS to register the installed user
copy. The command never enables or selects it. On macOS 27, manually enabling a
registered source may be needed even when programmatic enabling reports success
([Keyman report](https://github.com/keymanapp/keyman/issues/16704)).
[VietTelex's investigation](https://github.com/ptrinh/VietTelex/blob/main/docs/MACOS_IME_NOTES.md)
reports a similar visibility failure on unnotarized builds. An Apple
Development identity cannot substitute for Developer ID for
[Apple notarization](https://developer.apple.com/documentation/security/resolving-common-notarization-issues).
A Developer ID-signed, notarized build has not been tested for this probe.
Do not disable system security or edit system input-source preferences directly.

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
