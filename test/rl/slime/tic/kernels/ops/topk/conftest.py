"""MUSA-only setup for the RL-Kernel route_topk interface."""

import hashlib
import importlib
from pathlib import Path

import pytest
import torch
import torch_musa  # noqa: F401 -- registers MUSA
import triton

MODULES = {
    name: f"kernels.{name}.topk.topk" for name in ("goldens", "megatron", "sglang", "aligned")
}


def pytest_report_header(config):
    lines = [f"TopK: torch={torch.__version__}, torch_musa={torch_musa.__version__}, "
             f"triton={triton.__version__}; BF16 [T,80] K=7 / [T,128] K=8"]
    if torch.musa.is_available():
        index = torch.musa.current_device()
        lines.append(f"device=musa:{index} {torch.musa.get_device_name(index)}")
    paths = [
        Path(importlib.import_module("rl_engine.backends.musa.moe.topk.topk").__file__).resolve(),
        Path(importlib.import_module("rl_engine.backends.musa.moe.topk").__file__).resolve(),
    ] + [
        Path(importlib.import_module(module).__file__).resolve() for module in MODULES.values()
    ]
    for path in sorted(paths):
        lines.append(f"source={path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    return lines


@pytest.fixture(scope="session", autouse=True)
def musa():
    if not torch.musa.is_available():
        pytest.fail("TopK tests require MUSA; no CPU fallback or skipped acceptance")
    return torch.device("musa", torch.musa.current_device())


@pytest.fixture(scope="session")
def topk_op(musa):
    return _load("aligned")


def _load(name):
    module_name = MODULES[name]
    module = importlib.import_module(module_name)
    return module.topk


@pytest.fixture(scope="session")
def golden_op():
    return _load("goldens")


@pytest.fixture(scope="session")
def accuracy_impls(musa):
    return [(name, _load(name)) for name in ("megatron", "sglang", "aligned")]
