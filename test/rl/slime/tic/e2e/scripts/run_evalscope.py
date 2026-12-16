#!/usr/bin/env python3
"""Run one EvalScope round against the single-node TIC SGLang service."""

import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path


# Samples per question, maximum output tokens.
DATASETS = {
    "gsm8k": (1, 32768),
    "aime25": (64, 38912),
    "gpqa_diamond": (10, 38912),
    "ifeval": (5, 16384),
    "live_code_bench": (8, 32768),
}
PORTS = {"021": 14426, "qwen3": 14425}


def prepare_aime(source, target):
    # MathArena stores numeric answers; EvalScope expects strings.
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(source / "MathArena/aime_2025/data/train-00000-of-00001.parquet")
    answers = table["answer"].cast(pa.string())
    table = table.set_column(table.schema.get_field_index("answer"), "answer", answers)
    target.mkdir()
    pq.write_table(table, target / "train.parquet")


def run(args, dataset, output):
    repeats, max_tokens = DATASETS[dataset]
    batch = 128
    options = {"few_shot_num": 0}
    generation = {
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": True},
        "timeout": 7200,
    }
    if dataset == "gsm8k":
        options["local_path"] = str(args.datasets_root / "openai/gsm8k")
        generation.update(temperature=0, top_p=1, top_k=1)
        if args.model == "021":
            generation.update(extra_headers={"X-Data-Parallel-Rank": "0"}, timeout=43200)
        else:
            batch = 64
    elif dataset == "aime25":
        options.update(local_path=str(output / "aime25_data"), eval_split="train")
        if args.model == "021":
            generation["timeout"] = 43200
        else:
            generation["logprobs"] = True
            if args.group == "tic":
                batch = 64
    elif dataset == "live_code_bench":
        options["subset_list"] = ["release_v5"]

    port = os.environ.get("SERVER_PORT", PORTS[args.model])
    cmd = [
        "evalscope", "eval", "--eval-type", "openai_api",
        "--api-url", args.api_url or f"http://127.0.0.1:{port}/v1",
        "--api-key", "EMPTY", "--model", "base-model", "--model-id", "base-model",
        "--datasets", dataset, "--dataset-args", json.dumps({dataset: options}),
        "--generation-config", json.dumps(generation),
        "--eval-batch-size", str(args.batch_size or batch), "--repeats", str(repeats),
        "--work-dir", str(output), "--no-timestamp",
    ]
    if "local_path" in options:
        cmd.extend(["--dataset-hub", "local"])
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return

    output.mkdir(parents=True)
    if dataset == "aime25":
        prepare_aime(args.datasets_root, output / "aime25_data")
    start = time.monotonic()
    subprocess.run(cmd, check=True)
    elapsed = time.monotonic() - start
    (output / "timing.json").write_text(
        json.dumps({"step_time_s": elapsed, "n_gpus": 4, "command": cmd}, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=PORTS)
    parser.add_argument("group", choices=("baseline", "tic"))
    parser.add_argument("dataset", choices=[*DATASETS, "all", "suite"])
    parser.add_argument("--api-url", help="OpenAI API base URL ending in /v1")
    parser.add_argument("--datasets-root", type=Path, default=Path("/mnt/data/QA_center_base_path/datasets"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")

    root = args.output / args.model / args.group
    if args.dataset == "gsm8k":
        for index in (1, 2):
            run(args, "gsm8k", root / f"gsm8k-{index}")
    elif args.dataset in ("all", "suite"):
        if args.dataset == "all":
            run(args, "aime25", root / "aime25")
        for name in ("gpqa_diamond", "ifeval", "live_code_bench"):
            run(args, name, root / name)
    else:
        run(args, args.dataset, root / args.dataset)


if __name__ == "__main__":
    main()
