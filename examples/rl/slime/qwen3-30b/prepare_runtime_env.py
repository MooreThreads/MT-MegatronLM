#!/usr/bin/env python3
"""Prepare the Ray runtime environment for the local NIC topology."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml


def add_nic_env(env):
    topo = subprocess.check_output(["mthreads-gmi", "topo", "-m"], text=True, timeout=10)
    gpus = set(re.findall(r"\bGPU\d+\b", topo))
    nics = re.findall(r"^\s*NIC\d+:\s*(\S+)", topo, re.MULTILINE)
    if len(gpus) > len(nics) and any("bond" in nic for nic in nics):
        env.update(
            NVSHMEM_IBGDA_NIC_HANDLER="cpu",
            NVSHMEM_ENABLE_NIC_PE_MAPPING="1",
            NVSHMEM_HCA_LIST="mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1",
        )


def prepare_runtime_env(enable_tic):
    text = Path(__file__).with_name("runtime_env.yaml").read_text()
    if enable_tic:
        text = text.replace("  # TIC: ", "  ")
    names = set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)\}", text))
    missing = sorted(names.difference(os.environ))
    if missing:
        raise RuntimeError("Missing runtime environment variables: " + ", ".join(missing))

    config = yaml.safe_load(text)
    config["working_dir"] = os.path.expandvars(config["working_dir"])
    env = config["env_vars"]
    for key, value in env.items():
        env[key] = os.path.expandvars(value)

    try:
        add_nic_env(env)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[DeepEP] Topology probe failed: {exc}", file=sys.stderr)
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable-tic", choices=("0", "1"), default="0")
    args = parser.parse_args()

    try:
        print(json.dumps(prepare_runtime_env(args.enable_tic == "1")))
    except (OSError, RuntimeError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc
