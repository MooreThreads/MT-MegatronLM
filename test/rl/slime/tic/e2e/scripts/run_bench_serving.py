#!/usr/bin/env python3
"""Run or check a fixed-length Qwen3-30B-A3B SGLang benchmark."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from statistics import fmean


DATASET = Path("/ipfs/models/codex-e005-benchdata-20261203/ShareGPT_V3_unfiltered_cleaned_split.json")
SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
LENGTHS = (8192, 16384, 32768)


def summarize(path, length):
    with path.open() as stream:
        data = json.load(stream)
    if (data["completed"] != 64 or data["max_concurrency"] != 64
            or len(data["errors"]) != 64 or any(data["errors"])):
        raise ValueError(f"{path}: expected 64 successful requests at concurrency 64")
    if data["dataset_name"] != "random" or data["random_range_ratio"] != 1:
        raise ValueError(f"{path}: expected fixed-length random dataset")
    for key, size in (("input", 1024), ("output", length)):
        if data[f"{key}_lens"] != [size] * 64 or data[f"total_{key}_tokens"] != size * 64:
            raise ValueError(f"{path}: expected {size} {key} tokens per request")

    itls = data["itls"]
    if len(itls) != 64 or any(len(row) != length - 1 for row in itls):
        raise ValueError(f"{path}: incomplete inter-token latencies")
    metrics = {key: data[key] for key in ("output_throughput", "duration", "mean_tpot_ms", "mean_ttft_ms")}
    for start in range(0, length, 8192):
        # ITL[0] is the delay before the second token. TTFT is measured separately.
        segment = slice(max(0, start - 1), start + 8192 - 1)
        metrics[f"itl_{start // 1024}-{start // 1024 + 8}K_ms"] = fmean(
            fmean(row[segment]) for row in itls
        ) * 1000
    print(json.dumps({key: round(value, 2) for key, value in metrics.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("length", type=int, choices=LENGTHS)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=os.getenv("SERVER_PORT", "14425"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New result directory for this run")
    mode.add_argument("--check", type=Path, help="Check an existing result.jsonl without running SGLang")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.check:
        summarize(args.check, args.length)
        return

    result = args.output / "result.jsonl"
    cmd = [
        sys.executable, "-u", "-m", "sglang.bench_serving", "--backend", "sglang",
        "--host", args.host, "--port", str(args.port),
        "--model", os.getenv("MODEL_PATH", "/ipfs/models/Qwen3-30B-A3B"),
        "--dataset-name", "random", "--dataset-path", str(args.dataset), "--tokenize-prompt",
        "--random-input-len", "1024", "--random-output-len", str(args.length),
        "--random-range-ratio", "1", "--num-prompts", "64", "--max-concurrency", "64",
        "--warmup-requests", "4", "--seed", "42", "--output-details", "--output-file", str(result),
    ]
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return

    digest = hashlib.sha256()
    with args.dataset.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        parser.error(f"{args.dataset}: dataset SHA-256 differs from the original benchmark")
    args.output.mkdir(parents=True)
    with (args.output / "client.log").open("w") as log:
        print(shlex.join(cmd), file=log, flush=True)
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    summarize(result, args.length)


if __name__ == "__main__":
    main()
