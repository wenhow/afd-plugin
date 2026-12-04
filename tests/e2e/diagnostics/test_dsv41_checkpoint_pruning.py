from __future__ import annotations

import hashlib
import importlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SHARD = "model-00001-of-00002.safetensors"
DROPPED_SHARD = "model-00002-of-00002.safetensors"
MOE = "layers.0.ffn"
W_GATE = "layers.0.attn.indexer.compressor.wgate.weight"
ENGRAM = "layers.0.engram.embed.weight"
SHARED = f"{MOE}.shared_experts.w1.weight"


def write_shard(path, tensors):
    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def build_checkpoint(source, pruner):
    source.mkdir()
    config = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 1,
            "dspark_n_routed_experts": 3,
            "engram_layer_ids": [0],
        },
    }
    kept = {
        W_GATE: ("F32", [4, 2], bytes(range(32))),
        ENGRAM: ("I8", [2], b"EF"),
        SHARED: ("I8", [2], b"GH"),
        f"{MOE}.gate.weight": ("F32", [4, 2], bytes(range(32))),
        f"{MOE}.gate.bias_vl": ("F32", [4], bytes(range(16))),
        "mtp.0.ffn.experts.2.w1.weight": ("I8", [2], b"IJ"),
        "mtp.0.ffn.experts.2.w1.scale": ("U8", [1], b"K"),
        "mtp.0.ffn.gate.weight": ("F32", [3, 2], bytes(range(24))),
    }
    removed = {}
    for expert in range(4):
        tensors = kept if expert < 2 else removed
        tensors[f"{MOE}.experts.{expert}.w1.weight"] = ("I8", [1], bytes([expert]))
        tensors[f"{MOE}.experts.{expert}.w1.scale"] = ("U8", [1], bytes([expert + 10]))
    write_shard(source / SHARD, kept)
    write_shard(source / DROPPED_SHARD, removed)
    config_bytes = json.dumps(config).encode()
    weight_map = dict.fromkeys(kept, SHARD) | dict.fromkeys(removed, DROPPED_SHARD)
    index_bytes = json.dumps({"weight_map": weight_map}).encode()
    (source / "config.json").write_bytes(config_bytes)
    (source / pruner.INDEX_NAME).write_bytes(index_bytes)
    (source / "tokenizer.json").write_bytes(b"tokenizer fixture")
    profile = pruner.PreflightProfile(
        hashlib.sha256(config_bytes).hexdigest(),
        hashlib.sha256(index_bytes).hexdigest(),
        2,
        (),
    )
    return config, kept, profile


def read_shard(path):
    with path.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(size))
        payload = stream.read()
    return {
        name: (
            tensor["dtype"],
            tensor["shape"],
            payload[slice(*tensor["data_offsets"])],
        )
        for name, tensor in header.items()
        if name != "__metadata__"
    }


class CheckpointPruningTests(unittest.TestCase):
    def setUp(self):
        with patch.object(sys, "path", [str(ROOT / "tools/diagnostics"), *sys.path]):
            self.pruner = importlib.import_module("prune_dsv41_checkpoint")
            self.preflight = importlib.import_module("preflight_dsv41_a5_afd")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.source = self.directory / "original"
        self.destination = self.directory / "pruned"
        self.config, self.tensors, self.profile = build_checkpoint(
            self.source, self.pruner
        )

    def test_pruning_rebuilds_only_moe_and_preserves_source_bytes(self):
        original = {path.name: path.read_bytes() for path in self.source.iterdir()}
        self.pruner.prune_checkpoint(
            self.source, self.destination, 2, profile=self.profile
        )
        report = self.preflight.inspect_pruned_checkpoint(
            self.destination, self.profile
        )
        self.assertTrue(report["passed"])
        self.assertEqual((report["routed_experts"], report["shard_count"]), (2, 1))
        self.assertEqual(
            original, {path.name: path.read_bytes() for path in self.source.iterdir()}
        )
        output = read_shard(self.destination / SHARD)
        expected = self.tensors | {
            f"{MOE}.gate.weight": ("F32", [2, 2], bytes(range(16))),
            f"{MOE}.gate.bias_vl": ("F32", [2], bytes(range(8))),
        }
        self.assertEqual(output, expected)
        config = json.loads((self.destination / "config.json").read_bytes())
        self.config["text_config"]["n_routed_experts"] = 2
        self.assertEqual(config, self.config)
        self.assertEqual(
            (self.destination / "tokenizer.json").read_bytes(),
            original["tokenizer.json"],
        )
        self.assertFalse((self.destination / DROPPED_SHARD).exists())

    def test_dry_run_leaves_output_absent(self):
        result = self.pruner.prune_checkpoint(
            self.source, self.destination, 2, dry_run=True, profile=self.profile
        )
        self.assertEqual(result["removed_expert_tensors"], 4)
        self.assertFalse(self.destination.exists())

    def test_existing_and_nested_destinations_are_rejected(self):
        self.destination.mkdir()
        with self.assertRaises(FileExistsError):
            self.pruner.prune_checkpoint(
                self.source, self.destination, 2, profile=self.profile
            )
        with self.assertRaises(ValueError):
            self.pruner.prune_checkpoint(
                self.source, self.source / "nested", 2, profile=self.profile
            )
        self.assertEqual(list(self.destination.iterdir()), [])
        self.assertFalse((self.source / "nested").exists())

    def test_pruned_preflight_detects_changed_shard_inventory(self):
        self.pruner.prune_checkpoint(
            self.source, self.destination, 2, profile=self.profile
        )
        with (self.destination / SHARD).open("ab") as shard:
            shard.write(b"unexpected trailing bytes")
        with self.assertRaisesRegex(ValueError, "shard headers differ"):
            self.preflight.inspect_pruned_checkpoint(self.destination, self.profile)


if __name__ == "__main__":
    unittest.main()
