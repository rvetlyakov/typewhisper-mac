# GigaAM CPU streaming (development)

The existing batch GigaAM models remain unchanged. The native streaming runtime
uses the existing ONNX Runtime package and the TypeWhisper live transcription
SDK. Streaming requires a separate set of graphs from the original GigaAM
checkpoint; the currently published TypeWhisper batch snapshots do not contain
them. No Python process is used by TypeWhisper at runtime.

## Prepare a development model

Use the official GigaAM implementation pinned to commit
[323ca6982c2238f9a7dd728e769dce09e1bcb908](https://github.com/salute-developers/GigaAM/tree/323ca6982c2238f9a7dd728e769dce09e1bcb908)
(MIT). From the root of this repository, with Python 3.12 and uv:

```sh
uv venv --python 3.12 .venv-gigaam
VIRTUAL_ENV="$PWD/.venv-gigaam" uv pip install \
  'gigaam[torch] @ git+https://github.com/salute-developers/GigaAM.git@323ca6982c2238f9a7dd728e769dce09e1bcb908'

MODEL_DIR="$HOME/Library/Application Support/TypeWhisper-Dev/PluginData/com.typewhisper.gigaam/models/streaming/v4_rnnt"
.venv-gigaam/bin/python scripts/export-gigaam-streaming.py --output-dir "$MODEL_DIR"
```

The export command downloads the original model and creates the dynamic-context
frontend, encoder step, E2E predictor, joint and vocabulary. It records the
checkpoint-specific acoustic and RNN-T configuration in the manifest and refuses to replace
an existing directory. Export needs temporary space for the original checkpoint
and intermediate graphs. The optional `--int8` flag quantizes the encoder;
compare its accuracy and speed against FP32 before distributing it.

For Multilingual v2, use `--model multilingual_v2_rnnt` and the matching
`models/streaming/multilingual_v2_rnnt` directory. Only install models from
trusted sources.

Build and run the Debug app. Install/load the corresponding existing batch
model through GigaAM settings. With a compatible streaming bundle present, the
settings show Streaming transcription and the available contexts (160, 320 and
640 ms for a dynamic export).

**Streaming recognition and writing into another app are separate settings.**
With GigaAM streaming on, the host can recognize speech while recording and
reuse the live result even if the target field receives text only on stop. To
test text arriving in the field itself, use the direct-distribution Debug app,
grant it Microphone and Accessibility permissions, then turn on **Show live
transcript in the active text field** in Advanced settings. That setting is off
by default. Place the caret in a blank TextEdit document and keep recording
until a partial appears; seeing the final insertion alone does not pass.

Live field insertion requires a focused Accessibility text element whose
selection and edits the host can verify. Terminals and Electron apps are
excluded; many web fields do not meet that contract either. For these fields,
test the live indicator separately and verify a single final insertion instead
of treating it as proof of in-field updates. The App Store edition does not have
the cross-app live-field toggle.

The batch model remains available when streaming is disabled, unavailable, or
the host falls back after a failed streaming session. Restart the development
app after replacing the exported model assets. The local streaming bundle is
independent of the existing Hugging Face model cache. Keep a copy of the
original export outside the app data directory: deleting a downloaded model
through the host also removes its installed streaming bundle, and the current
development build cannot download it again automatically.

## Verification

Run the repository checks on an Apple Silicon Mac:

```sh
scripts/pr-preflight.sh upstream/main
swift test --package-path TypeWhisperPluginSDK --filter GigaAMPluginTests
GIGAAM_STREAMING_MODEL_DIR="$MODEL_DIR" \
  GIGAAM_AUDIO=/absolute/path/to/16khz-mono-pcm16-speech.wav \
  swift test --package-path TypeWhisperPluginSDK \
  --filter GigaAMPluginTests/testRealStreaming
```

For Multilingual v2 set GIGAAM_MODEL=multilingual_v2_rnnt and optionally
GIGAAM_LANGUAGE to a supported language. Use the same speech fixture for the
upstream Python reference and the Swift test. For a fresh FP32 export, pass
`--reference-audio /absolute/path/to/16khz-mono-pcm16-speech.wav` to the exporter
and set `GIGAAM_STREAMING_REFERENCE="$MODEL_DIR/reference-tokens.json"` when
running the tests (with the same language settings). Compare the output per context,
not across different contexts. Also run the host app tests and the App Store
development build as documented in CONTRIBUTING.md and AGENTS.md.

Manually verify intermediate text, final punctuation, cancellation, short and
long dictations, switching models and contexts, the disabled-streaming path,
and both English and Russian. Profile first partial latency and finalization
latency independently of the model's chunk size.

Set `GIGAAM_BENCHMARK=1` on the real packet-boundary test to record runtime
initialization, warm state creation, first partial, finalization and the real
time factor (inference wall time divided by the WAV duration). The reported
first-partial audio position counts samples fed before the first non-empty
hypothesis; it is not microphone-to-UI latency. Use an otherwise idle Mac for
timings and report the model, language and input packet size with the context.
For live latency, measure microphone capture and text insertion separately.

## Distribution status

This development bundle is not yet a published or pinned TypeWhisper download.
Do not enable third-party model URLs or add GPU/Neural Engine providers as part
of the CPU streaming change. Before a production PR, validate the original
model/export licenses, publish reviewed model artifacts with pinned revisions,
integrate their download/removal with the existing model store, and record
accuracy, latency and memory measurements on Apple Silicon. Capture English
screenshots and a 5–20 second MP4 of the final live behavior as required by
AGENTS.md.
