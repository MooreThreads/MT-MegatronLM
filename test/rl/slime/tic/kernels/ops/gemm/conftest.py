"""Ordinary GEMM accuracy and local Triton batch-invariance fixtures."""

import hashlib
import importlib
import inspect
import os
from pathlib import Path
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
import torch
import torch_musa  # noqa: F401
import triton

ROOT = Path(__file__).resolve().parents[3]


def pytest_report_header(config):
    return [f"GEMM: MUSA BF16; torch={torch.__version__}, "
            f"torch_musa={torch_musa.__version__}, triton={triton.__version__}"]


@pytest.fixture(scope="session")
def gemm_device():
    if os.environ.get("LD_PRELOAD"):
        pytest.fail("Ordinary GEMM must run without LD_PRELOAD")
    if os.environ.get("SLIME_DETERMINISM_PATCH", "0") != "0":
        pytest.fail("Ordinary GEMM requires SLIME_DETERMINISM_PATCH=0")
    if not inspect.isbuiltin(torch.matmul) or not inspect.isbuiltin(torch.nn.functional.linear):
        pytest.fail("Ordinary GEMM requires unpatched PyTorch matmul/linear")
    if not torch.musa.is_available():
        pytest.fail("MUSA is required; no CPU fallback or skipped acceptance")
    device = torch.device("musa", torch.musa.current_device())
    print("GEMM_DEVICE", torch.musa.get_device_properties(device))
    return device


@pytest.fixture(scope="session")
def accuracy_impl(request, gemm_device):
    return request.param, _load(request.param), gemm_device


@pytest.fixture(scope="session")
def accuracy_impls(gemm_device):
    return [(name, _load(name)) for name in ("torch", "te", "sglang", "megatron", "aligned")]


def _load(implementation):
    if implementation == "aligned":
        module_name = "kernels.aligned.gemm.gemm"
    elif implementation in ("torch", "te", "sglang"):
        module_name = f"kernels.megatron.gemm.{implementation}_gemm"
    else:
        module_name = f"kernels.{implementation}.gemm.gemm"
    module = importlib.import_module(module_name)
    path = Path(module.__file__).resolve()
    print(f"\nGEMM_SOURCE {path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    return module.gemm


@pytest.fixture
def assert_bytes():
    def compare(actual, expected, context=""):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, context
        a, b = actual.detach().cpu().contiguous(), expected.detach().cpu().contiguous()
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), context
        bad = (a.reshape(-1).view(torch.uint8) != b.reshape(-1).view(torch.uint8)).nonzero().flatten()
        if bad.numel():
            diff = (a.float() - b.float()).abs()
            pytest.fail(f"{context}: max_abs_diff={diff.max().item()}, byte_mismatches={bad.numel()}, "
                        f"first_byte={bad[0].item()}")
    return compare
