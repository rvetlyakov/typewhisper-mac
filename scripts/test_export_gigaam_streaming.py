#!/usr/bin/env python3
"""Dependency-free checks for the streaming exporter's ONNX interface validation."""
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace


spec = importlib.util.spec_from_file_location(
    "export_gigaam_streaming", Path(__file__).with_name("export-gigaam-streaming.py")
)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class Session:
    def __init__(self, inputs, outputs):
        self.inputs = [SimpleNamespace(name=name) for name in inputs]
        self.outputs = [SimpleNamespace(name=name) for name in outputs]

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs


class GraphContractTests(unittest.TestCase):
    def test_exact_inputs_required(self):
        with self.assertRaises(RuntimeError):
            exporter.validate_graph_contract(
                Session(["features", "context_frames"], ["encoded"]),
                ["features", "context_frames", "cache_0"], ["encoded"],
            )

    def test_outputs_required(self):
        with self.assertRaises(RuntimeError):
            exporter.validate_graph_contract(
                Session(["features", "context_frames"], ["encoded"]),
                ["features", "context_frames"], ["encoded", "next_cache_0"],
            )

    def test_unexpected_inputs_rejected(self):
        with self.assertRaises(RuntimeError):
            exporter.validate_graph_contract(
                Session(["features", "context_frames", "unexpected"], ["encoded"]),
                ["features", "context_frames"], ["encoded"],
            )

    def test_additional_outputs_allowed(self):
        exporter.validate_graph_contract(
            Session(["context_frames", "features"], ["encoded", "diagnostic"]),
            ["features", "context_frames"], ["encoded"],
        )


if __name__ == "__main__":
    unittest.main()
