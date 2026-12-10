# GigaAM v4: Apple Silicon acceleration spike

This branch is based on the fork's current main (same source tree as upstream
`22e4629a`). It does not import the separate CPU streaming branch. Installed
applications, weights, model defaults, and production code are unchanged.

## Measurements on an M3 Pro

macOS 27.2.1, 18 GiB, ONNX Runtime 1.23.2 Python wheel. This is a development
probe, not a result for the bundled Swift ONNX Runtime 1.24.2. The probe used the
existing INT8 V4 encoder at revision `9ae7c36c`, production frontend, and CPU
RNNT Advance decoder with E2E head readout. Two synthetic speech fixtures (RU
and EN, PCM16 mono at 16 kHz) were clipped at 1, 3 and up to 7 seconds. These
are single-utterance batch tests, not live microphone/UI latency or a WER test.

Seven warmed runs per input; median waveform-to-token latency in ms, excluding
model initialization. Separate ORT profile run checked provider assignment.

| Input | CPU | Core ML EP: CPU + NE, NeuralNetwork |
| --- | ---: | ---: |
| RU, 1 s | 30.0 | 57.8 |
| RU, 3 s | 61.1 | 114.9 |
| RU, 6.95 s | 128.2 | 242.5 |
| EN, 1 s | 30.8 | 64.7 |
| EN, 3 s | 63.4 | 112.7 |
| EN, 6.72 s | 121.9 | 226.4 |

CPU + NE matched the CPU E2E tokens on all six inputs but took 1.8–2.1 times
as long. Encoder initialization in this run was 575 ms on CPU and 3,893 ms
with this provider. ORT reported 254 Core ML partitions and numerous CPU
operations. That establishes fragmentation, not time actually spent on the
Neural Engine. NeuralNetwork with CPU + GPU or ALL failed prediction. All
three MLProgram configurations tested (CPU + GPU, CPU + NE, ALL) failed at
the attention reshape. Do not enable this configuration by default.

## Public references and their limits

- [GigaAM v4 upstream](https://github.com/salute-developers/GigaAM) defines the
  reference architecture and real streaming contexts. Batch acceleration here
  is separate from changing chunk sizes or implementing streaming.
- [GigaAM Liquid](https://github.com/dubr1k/GigaAMGUI/blob/main/src/core/asr/zapformer_onnx.py)
  also documents the INT8 attention reshape problem with MLProgram. Its
  NeuralNetwork workaround does not establish GPU compatibility for our build.
- [Independent V4 Core ML model](https://huggingface.co/ilsvls/gigaam-v4-coreml)
  is a FP16 native encoder candidate with a separate decoder contract. Its
  published 1,024-mel-frame profile is roughly 10 s; padding is a real cost
  for short dictation. The published M3 Pro figures are quality, not latency
  versus TypeWhisper. The [Core AI port](https://huggingface.co/ilsvls/gigaam-v4-coreai)
  is an optional macOS 27+ experiment, not a replacement for macOS 14 support.
- [V4 MLX demo and benchmark](https://huggingface.co/zvasil/GigaAM-v4-e2e-rnnt-mlx/blob/main/README.en.md)
  reports 1.99–2.32 times faster end-to-end file processing on **M4 Pro** versus
  official PyTorch CPU for two long recordings. This does not predict speed
  versus Swift/ONNX INT8 on 1–7 s clips. MLX Swift would target GPU, not ANE.
- [gigastt ANE implementation](https://github.com/ekhodzitsky/gigastt/blob/main/docs/ane-backend.md)
  is useful for its fixed-shape bucketing design, but its documented direct ANE
  packages are for V3 RNNT, not V4 E2E. [FluidAudio](https://github.com/FluidInference/FluidAudio)
  is a Swift/Core ML integration and measurement reference, not a GigaAM runtime.

## Recommended next experiment

Benchmark a contiguous native FP16 Core ML V4 encoder first, with short fixed
profiles (for example 128/256/512/1024 mel frames, after proving masks and
padding are numerically safe). Try the existing 1024 release as a compatibility
control, then convert smaller profiles; pin the source and verify checksums.
Keep the frontend and greedily decoded E2E output comparable. The published
native encoder returns unprojected features, so it is not drop-in for the
current dual-head ONNX Advance graph: use matching E2E projection and decoder
weights, or export the equivalent projected output and validate token parity.

Compare CPU, CPU + GPU, and CPU + NE separately with identical profiles, then
test ALL only if justified. Use an Instruments trace or a Core ML compute plan
to check placement; a selected mode is not proof of actual device execution.
Measure end-to-end p50/p95 before and after warm-up, encoder/decoder time, RAM,
and output quality on the same RU/EN corpus. Preserve a safe CPU fallback.
Only port the encoder to MLX Swift if native Core ML fails latency or quality
targets. No Python runtime, new default model, or UI change in this spike.
