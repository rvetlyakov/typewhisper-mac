#!/usr/bin/env python3
"""Prepare a local TypeWhisper CPU streaming bundle from official GigaAM weights.

This is developer tooling, not a dependency of the app. Install the pinned
upstream GigaAM version documented in docs/gigaam-streaming.md before running.
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("v4_rnnt", "multilingual_v2_rnnt"), default="v4_rnnt")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--int8", action="store_true", help="Quantize encoder MatMul/Gemm weights for CPU experiments")
    parser.add_argument("--reference-audio", type=Path, help="Optional 16 kHz mono PCM WAV for PyTorch token parity")
    args = parser.parse_args()
    destination = args.output_dir.expanduser().resolve()
    if destination.exists():
        parser.error(f"Refusing to overwrite an existing directory: {destination}")

    import gigaam
    import torch

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gigaam-streaming-", dir=destination.parent) as work:
        work = Path(work)
        exported = work / "export"
        exported.mkdir()
        bundle = work / "bundle"
        bundle.mkdir()

        stream = gigaam.load_model(
            args.model, fp16_encoder=False, device="cpu",
            streaming=True, future_context_ms=640,
        )
        preprocessor = stream.model.preprocessor
        geometry = (
            int(preprocessor.n_fft), int(preprocessor.hop_length),
            int(stream.model.cfg.preprocessor.features), bool(preprocessor.center),
        )
        if geometry != (320, 160, 64, False) or int(stream.sample_rate) != 16_000:
            raise RuntimeError(f"Incompatible bundled preprocessor geometry: {geometry}")

        prefix = stream.to_onnx(str(exported), dtype=torch.float32, dynamic_context=True)
        manifest = json.loads((exported / "streaming.json").read_text())
        if prefix != manifest["model_name"] or prefix != f"{args.model}_dynamic":
            raise RuntimeError("Unexpected GigaAM export prefix")

        decoder = stream.model.heads["e2e"].decoder
        decoding = stream.model.decodings["e2e"]
        manifest.update(
            fft_size=geometry[0], hop_size=geometry[1],
            feature_channels=geometry[2], center=geometry[3],
            prediction_hidden_size=int(decoder.pred_hidden),
            prediction_layers=int(decoder.lstm.num_layers),
            max_symbols_per_step=int(decoding.max_symbols),
        )

        graphs = (
            manifest["frontend"]["file"],
            manifest["step"]["file"],
            f"{prefix}_e2e_decoder.onnx",
            f"{prefix}_e2e_joint.onnx",
        )
        for filename in graphs:
            graph = exported / filename
            if args.int8 and filename == manifest["step"]["file"]:
                from onnxruntime.quantization import QuantType, quantize_dynamic

                quantize_dynamic(
                    str(graph), str(bundle / filename),
                    op_types_to_quantize=["MatMul", "Gemm"],
                    weight_type=QuantType.QInt8,
                    use_external_data_format=True,
                )
            else:
                shutil.copy2(graph, bundle / filename)
                # The upstream exporter namespaces external tensors by graph stem.
                for sidecar in exported.glob(f"{graph.stem}_*"):
                    if sidecar.is_file():
                        shutil.copy2(sidecar, bundle / sidecar.name)

        tokenizer = decoding.tokenizer
        pieces = [tokenizer.id_to_str(index) for index in range(len(tokenizer))]
        if any("\n" in piece or "\r" in piece for piece in pieces):
            raise RuntimeError("Unexpected newline in tokenizer vocabulary")
        if decoding.blank_id != len(pieces) or "<blk>" in pieces:
            raise RuntimeError("Unexpected RNN-T blank token")
        pieces.append("<blk>")
        (bundle / f"{prefix}_e2e_vocab.txt").write_text(
            "".join(f"{piece} {index}\n" for index, piece in enumerate(pieces)),
            encoding="utf-8",
        )
        # Include every external tensor sidecar, not just the ONNX graphs.
        manifest["artifact_sizes"] = {
            path.name: path.stat().st_size
            for path in sorted(bundle.iterdir())
            if path.is_file()
        }
        (bundle / "streaming.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
        )

        # Fail before installing a bundle with missing external tensor files or
        # incompatible graph names. A Swift/ONNX inference test is still required.
        import onnxruntime as ort

        options = ort.SessionOptions()
        for filename in graphs:
            session = ort.InferenceSession(
                str(bundle / filename), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            if filename == manifest["step"]["file"]:
                if "context_frames" not in {item.name for item in session.get_inputs()}:
                    raise RuntimeError("Expected a dynamic-context encoder")
            del session

        if args.reference_audio:
            import soundfile as sf

            samples, sample_rate = sf.read(args.reference_audio, dtype="float32")
            if sample_rate != 16_000 or samples.ndim != 1 or sf.info(args.reference_audio).subtype != "PCM_16":
                raise ValueError("Reference audio must be 16 kHz mono PCM16")
            waveform = torch.from_numpy(samples)
            reference = {}
            for context in (160, 320, 640):
                stream.set_future_context_ms(context)
                for packet in waveform.split(1600):
                    stream.transcribe_partial(packet)
                stream.flush()
                reference[str(context)] = [int(token) for token in stream.decoder_states["e2e"].tokens]
            (bundle / "reference-tokens.json").write_text(
                json.dumps(reference, indent=2) + "\n", encoding="utf-8",
            )

        bundle.rename(destination)
    print(f"Installed streaming assets: {destination}")


if __name__ == "__main__":
    main()
