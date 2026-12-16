"""MUSA fixtures and byte-level comparisons for the extracted RoPE module."""

import hashlib
import importlib
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import torch
import torch_musa  # noqa: F401
import triton

from kernels.aligned.rope import rope as aligned_rope

ROOT = Path(__file__).resolve().parents[3]
MODULES = [
    "kernels.aligned.rope.rope",
    "kernels.goldens.rope.rope",
    "kernels.megatron.rope.rope",
    "kernels.sglang.rope.rope",
]
CAPACITY = 262400
ROTARY_BASE = 10_000_000


def pytest_report_header(config):
    lines = [f"torch={torch.__version__}, torch_musa={torch_musa.__version__}, triton={triton.__version__}"]
    for name in MODULES:
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        lines.append(f"source={path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    return lines


@pytest.fixture(scope="session")
def musa():
    if not torch.musa.is_available():
        pytest.fail("MUSA is required; no CPU fallback or skipped acceptance")
    return torch.device("musa", torch.musa.current_device())


@pytest.fixture(scope="session", params=[torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def dtype(request):
    return request.param


@pytest.fixture(scope="session")
def cache(dtype, musa):
    return aligned_rope.build_cos_sin_cache(dtype=dtype, device=musa)


@pytest.fixture(scope="session")
def accuracy_impls(musa):
    implementations = []
    for name in ("megatron", "sglang", "aligned"):
        module = importlib.import_module(f"kernels.{name}.rope.rope")
        cache = module.build_cos_sin_cache(CAPACITY, rotary_base=ROTARY_BASE, dtype=torch.bfloat16, device=musa)
        assert cache.shape == (CAPACITY, 128)
        assert cache.device == musa and cache.dtype == torch.bfloat16
        assert torch.isfinite(cache).all()
        implementations.append((name, module.rope_forward, cache))
    return implementations


@pytest.fixture
def assert_bytes():
    def compare(actual, expected, label=""):
        assert actual.shape == expected.shape, label
        assert actual.dtype == expected.dtype, label
        a = actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        b = expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        bad = (a != b).nonzero().flatten()
        if bad.numel():
            pytest.fail(f"{label}: byte_mismatches={bad.numel()}, first_byte={bad[0].item()}")
    return compare
