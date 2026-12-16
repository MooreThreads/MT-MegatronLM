"""GEMM repeat, batch and layout invariance checks."""

import pytest
import torch

from .test_accuracy import PROJECTIONS, make_inputs


def pytest_generate_tests(metafunc):
    if "accuracy_impl" not in metafunc.fixturenames:
        return
    selected = metafunc.config.getoption("--gemm-invariance-impl")
    if selected == "mudnn":
        selected = "torch"
    names = [selected] if selected else ["aligned"]
    metafunc.parametrize("accuracy_impl", names, indirect=True, scope="session")


def _inputs(shape, device, seed):
    return tuple(t.to(device) for t in make_inputs(*shape, seed=seed))


@pytest.mark.parametrize("shape", [
    (8, 2048, 5120), (32, 2048, 5120), (8, 4096, 2048),
    (32, 4096, 2048), (8, 2048, 128), (32, 2048, 128), (512, 2048, 128),
])
def test_invariance_repeat(shape, accuracy_impl, assert_bytes):
    _, gemm, device = accuracy_impl
    a, b = _inputs(shape, device, seed=321)
    expected = gemm(a, b)
    for repeat in range(1, 10):
        assert_bytes(gemm(a, b), expected, f"shape={shape}, seed=321, repeat={repeat}")


@pytest.mark.parametrize("shape", [(32, 2048, 5120), (32, 4096, 2048),
                                   (32, 2048, 128), (512, 2048, 128)])
def test_invariance_chunks_padding_and_row_order(shape, accuracy_impl, assert_bytes):
    _, gemm, device = accuracy_impl
    a, b = _inputs(shape, device, seed=456)
    full = gemm(a, b)
    chunks = torch.cat([gemm(a[start:start + 8], b) for start in range(0, shape[0], 8)])
    assert_bytes(chunks, full, f"shape={shape}, seed=456, chunks of 8")
    target = a[:8].clone()
    expected = full[:8]
    for position in (0, (shape[0] - 8) // 2, shape[0] - 8):
        padded, _ = _inputs(shape, device, seed=789)
        padded[position:position + 8] = target
        out = gemm(padded, b)
        assert_bytes(out[position:position + 8], expected, f"shape={shape}, padding position={position}")
    permutation = torch.randperm(shape[0], generator=torch.Generator().manual_seed(654)).to(device)
    permuted = gemm(a[permutation], b)
    assert_bytes(permuted[torch.argsort(permutation)], full, f"shape={shape}, permutation seed=654")


@pytest.mark.parametrize("k,n", PROJECTIONS)
def test_invariance_batch_size(k, n, accuracy_impl, assert_bytes):
    name, gemm, device = accuracy_impl
    a, b = _inputs((512, k, n), device, seed=456)
    full = gemm(a, b)
    for m in (1, 8, 32, 128):
        assert_bytes(gemm(a[:m], b), full[:m], f"{name}, K={k}, N={n}, M={m} vs 512")
