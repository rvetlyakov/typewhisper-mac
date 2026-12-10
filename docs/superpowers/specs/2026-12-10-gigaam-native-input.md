# GigaAM native input: compatibility experiment

TypeWhisper already produces live GigaAM snapshots. Its Accessibility field
writer succeeds in TextEdit but can report an accepted write without changing
a Safari or Codex field. Keep that path and the App Store build unchanged.

## Approaches

- Browser extension: promising for Safari and ChatGPT in the browser, but does
  not cover Codex or Telegram desktop.
- Synthetic typing: covers more editors, but cannot safely rewrite provisional
  words. No automatic backspaces or repeated paste.
- InputMethodKit: selected for the experiment. A separate input source can offer
  editable marked text and a single explicit commit through the system input
  client. It must not be installed or selected by the normal TypeWhisper build.

## Acceptance

First ship an isolated, manually enabled test source with deterministic
English fixture text. Test replacement, commit once, cancel, ordinary typing,
and switching fields; never trigger the fixture in secure input. Verify the
same cases in TextEdit, Safari, Codex and Telegram separately. Do not claim
compatibility from a successfully compiled bundle alone.

Only after the target clients pass, connect GigaAM in the direct-download
development build. The host should send snapshots only for the opted-in session;
the selected input source owns its focused client and marked range. Cancel
rather than re-target when the client or secure-input state changes. Suppress
the host's final paste only after the input client has accepted responsibility;
ambiguous commit delivery must not cause a second automatic write. Audio,
model loading and the current Accessibility fallback stay unchanged. Do not
ship input-source registration, new privileges, or any transport in this spike.
