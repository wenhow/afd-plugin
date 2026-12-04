#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Build a separate DeepSeek-V4.1-Flash checkpoint for functional diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import tempfile
from dataclasses import replace
from pathlib import Path

from preflight_dsv41_a5_afd import (
    DEFAULT_PROFILE,
    PRUNED_CHECKPOINT_MANIFEST,
    PreflightProfile,
    inspect_checkpoint,
    read_safetensors_header,
)

DEFAULT_ROUTED_EXPERTS = 128
INDEX_NAME = "model.safetensors.index.json"
COPY_CHUNK_BYTES = 16 * 1024**2
SAFETENSORS_HEADER_ALIGNMENT = 8
# The pinned V4.1 index has separate mtp.* experts with their own config.
EXPERT = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(.+)$")
ROUTER = re.compile(r"^layers\.\d+\.ffn\.gate\.(?:weight|bias|bias_vl)$")


def write_json(path: Path, value: dict) -> str:
    data = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_shard(
    source: Path,
    destination: Path,
    names: set[str],
    *,
    source_experts: int,
    retained: int,
) -> int:
    with source.open("rb") as original:
        header, _ = read_safetensors_header(original)
        payload_start = original.tell()
        rewritten = {}
        if "__metadata__" in header:
            rewritten["__metadata__"] = header.pop("__metadata__")
        size = 0
        segments = []
        for name in sorted(names, key=lambda name: header[name]["data_offsets"]):
            tensor = header[name]
            start, end = tensor["data_offsets"]
            shape = tensor["shape"]
            if ROUTER.fullmatch(name):
                if (
                    not shape
                    or shape[0] != source_experts
                    or (end - start) % source_experts
                ):
                    raise ValueError(f"unexpected expert axis for {name}")
                end = start + (end - start) // source_experts * retained
                shape = [retained, *shape[1:]]
            length = end - start
            rewritten[name] = {
                **tensor,
                "shape": shape,
                "data_offsets": [size, size + length],
            }
            segments.append((start, length))
            size += length

        header_bytes = json.dumps(
            rewritten, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        header_bytes += b" " * (-len(header_bytes) % SAFETENSORS_HEADER_ALIGNMENT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            output.write(struct.pack("<Q", len(header_bytes)))
            output.write(header_bytes)
            for start, remaining in segments:
                original.seek(payload_start + start)
                while remaining:
                    chunk = original.read(min(remaining, COPY_CHUNK_BYTES))
                    if not chunk:
                        raise ValueError(f"truncated tensor in {source.name}")
                    output.write(chunk)
                    remaining -= len(chunk)
    return size


def prune_checkpoint(
    source: Path,
    destination: Path,
    retained: int,
    *,
    dry_run: bool = False,
    profile: PreflightProfile = DEFAULT_PROFILE,
) -> dict:
    if destination.is_symlink():
        raise FileExistsError(f"destination must be a new directory: {destination}")
    source, destination = source.resolve(), destination.resolve()
    if (
        source == destination
        or source in destination.parents
        or destination in source.parents
    ):
        raise ValueError("source and destination must be separate, non-nested paths")
    if destination.exists():
        raise FileExistsError(f"destination must be a new directory: {destination}")
    original = inspect_checkpoint(source, profile)
    if not original["passed"]:
        raise ValueError("source config and index must match the locked V4.1 checkpoint")
    config = json.loads((source / "config.json").read_bytes())
    text_config = config["text_config"]
    source_experts = text_config["n_routed_experts"]
    if not 0 < text_config["num_experts_per_tok"] <= retained < source_experts:
        raise ValueError("retain at least top-k and fewer than the original experts")
    text_config["n_routed_experts"] = retained

    index = json.loads((source / INDEX_NAME).read_bytes())
    weights = {}
    shard_names: dict[str, set[str]] = {}
    expert_sets: dict[tuple[int, str], set[int]] = {}
    for name, shard in index["weight_map"].items():
        expert = EXPERT.fullmatch(name)
        if expert:
            layer, expert_number, component = expert.groups()
            expert_id = int(expert_number)
            expert_sets.setdefault((int(layer), component), set()).add(expert_id)
            if expert_id >= retained:
                continue
        weights[name] = shard
        shard_names.setdefault(shard, set()).add(name)
    expected_ids = set(range(source_experts))
    expected_layers = set(range(text_config["num_hidden_layers"]))
    if {layer for layer, _ in expert_sets} != expected_layers or any(
        ids != expected_ids for ids in expert_sets.values()
    ):
        raise ValueError("expected complete per-expert weight and scale namespaces")
    removed = len(index["weight_map"]) - len(weights)
    identity = {
        "schema_version": 1,
        "source_sha256": original["sha256"],
        "source_routed_experts": source_experts,
        "routed_experts": retained,
        "removed_expert_tensors": removed,
    }
    if dry_run:
        return identity

    index["weight_map"] = weights
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as staging:
        target = Path(staging)
        payload_bytes = 0
        for shard, names in shard_names.items():
            payload_bytes += write_shard(
                source / shard,
                target / shard,
                names,
                source_experts=source_experts,
                retained=retained,
            )
            print(f"Wrote {shard}", flush=True)
        for item in source.iterdir():
            if (
                item.is_file()
                and item.name not in ("config.json", PRUNED_CHECKPOINT_MANIFEST)
                and not item.name.endswith(
                    (".safetensors", ".index.json", ".bin", ".pt", ".pth")
                )
                and not (target / item.name).exists()
            ):
                shutil.copyfile(item, target / item.name)
        index.setdefault("metadata", {})["total_size"] = payload_bytes
        config_hash = write_json(target / "config.json", config)
        index_hash = write_json(target / INDEX_NAME, index)
        inspected = inspect_checkpoint(
            target,
            replace(
                profile,
                config_sha256=config_hash,
                index_sha256=index_hash,
                shard_count=len(shard_names),
            ),
        )
        if not inspected["passed"]:
            raise ValueError("generated checkpoint did not pass its header inspection")
        identity.update(
            sha256=inspected["sha256"],
            shards=inspected["shards"],
            tensor_payload_bytes=payload_bytes,
        )
        write_json(target / PRUNED_CHECKPOINT_MANIFEST, identity)
        destination.mkdir()
        for item in sorted(target.iterdir()):
            if item.name != PRUNED_CHECKPOINT_MANIFEST:
                item.rename(destination / item.name)
        (target / PRUNED_CHECKPOINT_MANIFEST).rename(
            destination / PRUNED_CHECKPOINT_MANIFEST
        )
    return identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--num-experts", type=int, default=DEFAULT_ROUTED_EXPERTS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = prune_checkpoint(
        args.src, args.dst, args.num_experts, dry_run=args.dry_run
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "shards"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
