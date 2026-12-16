"""ROPE accuracy, golden self-checks and interface contracts."""

import math
from pathlib import Path

import pytest
import torch

from kernels.ops.accuracy import assert_aligned_accuracy
from kernels.goldens.rope import rope as golden
from kernels.goldens.rope.rope import cos_sin, rope
from kernels.aligned.rope.rope import build_cos_sin_cache, rope_forward

CAPACITY = 262400
ROTARY_BASE = 10_000_000
TOKENS = [8, 32, 512, 1024, 4096, 16384]


@pytest.mark.parametrize("tokens", [9, 33, 257, 1023])
@pytest.mark.parametrize("position_mode", ["prefix", "packed", "high", "random"])
def test_accuracy_rope(accuracy_impls, musa, record_property, tokens, position_mode):
    # Qwen3-30B-A3B: Q/K heads=32/4, head_dim=128, base=1e7.
    gen = torch.Generator(device="cpu").manual_seed(0)
    q, k = (torch.randn(tokens, h, 128, generator=gen).to(torch.bfloat16) for h in (32, 4))
    if position_mode == "prefix":
        positions = torch.arange(tokens)
    elif position_mode == "packed":
        # Two packed sequences, with a nontrivial reset in the middle.
        split = tokens // 3
        positions = torch.cat((torch.arange(split), torch.arange(tokens - split)))
    elif position_mode == "random":
        position_gen = torch.Generator(device="cpu").manual_seed(0)
        positions = torch.randint(
            CAPACITY, (tokens,), generator=position_gen, dtype=torch.int64, device="cpu"
        )
    else:
        positions = torch.arange(CAPACITY - tokens, CAPACITY)
    assert Path(golden.__file__).resolve().name == "rope.py"
    reference = golden.rope(positions, q, k, ROTARY_BASE, return_aux=True)
    device_positions = positions.to(musa)
    rows = []
    for implementation, forward, cache in accuracy_impls:
        with torch.no_grad():
            out_q, out_k = forward(device_positions, q.to(musa), cache=cache, key=k.to(musa))
            cos, sin = cache.index_select(0, device_positions).chunk(2, dim=-1)
        for label, actual, expected in zip(
            ("query", "key", "cos", "sin"), (out_q, out_k, cos, sin), reference
        ):
            context = f"{implementation}, T={tokens}, positions={position_mode}, {label}"
            assert expected.device.type == "cpu" and expected.dtype == torch.float64, context
            assert actual.device == musa and actual.dtype == torch.bfloat16, context
            assert actual.shape == expected.shape, context
            value = actual.detach().cpu().double()
            assert torch.isfinite(value).all() and torch.isfinite(expected).all(), context
            diff = (value - expected).abs()
            rows.append({
                "implementation": implementation, "tokens": tokens, "positions": position_mode,
                "output": label, "shape": tuple(actual.shape), "dtype": str(actual.dtype),
                "elements": diff.numel(), "mean_abs_diff": diff.mean().item(),
                "max_abs_diff": diff.max().item(),
            })
    errors = {}
    for row in rows:
        record_property("rope_error", row)
        metrics = errors.setdefault(row["output"], {})
        metrics[row["implementation"]] = (row["mean_abs_diff"], row["max_abs_diff"])
    for label, metrics in errors.items():
        assert_aligned_accuracy(f"rope T={tokens}, positions={position_mode}", label, metrics)


def test_fp64_golden_against_scalar_math():
    positions = torch.tensor([0, 1, 17, 262399], dtype=torch.int64)
    gen = torch.Generator().manual_seed(9)
    q, k = (torch.randn(4, h, 8, generator=gen).bfloat16() for h in (3, 1))
    outputs = rope(positions, q, k, return_aux=True)
    assert all(t.device.type == "cpu" and t.dtype == torch.float64 for t in outputs)
    for actual, tensor in zip(outputs[:2], (q, k)):
        expected = torch.empty(tensor.shape, dtype=torch.float64)
        for row, position in enumerate(positions.tolist()):
            for head in range(tensor.shape[1]):
                for dim in range(4):
                    # Match the defined inverse-frequency then angle stages.
                    # Direct position / pow differs by one FP64 ULP at high positions.
                    inverse = 1.0 / math.pow(10_000_000, 2 * dim / 8)
                    angle = position * inverse
                    first, second = tensor[row, head, dim].item(), tensor[row, head, dim + 4].item()
                    expected[row, head, dim] = first * math.cos(angle) - second * math.sin(angle)
                    expected[row, head, dim + 4] = second * math.cos(angle) + first * math.sin(angle)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(actual[0], tensor[0].double(), atol=0, rtol=0)
        # Catch accidental FP32/BF16 output round trips.
        assert not torch.equal(actual, actual.float().double())


def test_golden_packed_positions_and_aux():
    q = torch.arange(24, dtype=torch.float32).reshape(3, 1, 8).bfloat16()
    positions = torch.tensor([0, 1, 0], dtype=torch.int32)
    out_q, out_k, cos, sin = rope(positions, q, q, return_aux=True)
    torch.testing.assert_close(out_q, out_k, atol=0, rtol=0)
    torch.testing.assert_close(out_q[[0, 2]], q[[0, 2]].double(), atol=0, rtol=0)
    torch.testing.assert_close(cos[[0, 2]], torch.ones(2, 4, dtype=torch.float64))
    torch.testing.assert_close(sin[[0, 2]], torch.zeros(2, 4, dtype=torch.float64))
    plain = rope(positions, q, q)
    assert len(plain) == 2
    torch.testing.assert_close(plain[0], out_q, atol=0, rtol=0)


@pytest.mark.parametrize("invalid", ["dtype", "shape", "heads", "negative", "odd_dim", "base"])
def test_golden_invalid_inputs(invalid):
    positions = torch.tensor([0, 1])
    q = torch.ones(2, 1, 8, dtype=torch.bfloat16)
    k = q.clone()
    if invalid == "dtype":
        q = q.float()
    elif invalid == "shape":
        q = q.flatten(1)
    elif invalid == "heads":
        k = k[..., :4]
    elif invalid == "negative":
        positions[0] = -1
    elif invalid == "odd_dim":
        q, k = q[..., :7], k[..., :7]
    with pytest.raises(ValueError):
        rope(positions, q, k, rotary_base=0 if invalid == "base" else 10_000_000)


def test_golden_cache_requires_integer_positions():
    with pytest.raises(ValueError, match="int32 or int64"):
        cos_sin(torch.tensor([0.0, 1.0]))


def inputs(tokens, dtype, device, heads=(32, 4), seed=0):
    gen = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(tokens, h, 128, generator=gen).to(dtype).to(device) for h in heads)


def reference(x, positions, cache):
    x = x.detach().cpu().float()
    cs = cache[positions.long()].detach().cpu().float().unsqueeze(1)
    first, second = x[..., :64], x[..., 64:]
    cos, sin = cs[..., :64], cs[..., 64:]
    return torch.cat((first * cos - second * sin, second * cos + first * sin), -1)


@pytest.mark.parametrize("capacity", [1, 17, 262400])
def test_cache_matches_megatron_musa(capacity, dtype, musa, assert_bytes):
    got = build_cos_sin_cache(capacity, dtype=dtype, device=musa)
    # Independent native Megatron path: repeat frequencies to full rotary_dim,
    # perform cos/sin in the apply layout, cast, then pack their first halves.
    inverse = 1.0 / (10_000_000 ** (torch.arange(0, 128, 2, device=musa, dtype=torch.float32) / 128))
    positions = torch.arange(capacity, device=musa, dtype=torch.float32) + 0
    half = torch.outer(positions, inverse)
    full = torch.cat((half, half), dim=-1)[:, None, None, :]
    cos = (full.cos() * 1.0).to(dtype)[:, 0, 0, :64]
    sin = (full.sin() * 1.0).to(dtype)[:, 0, 0, :64]
    expected = torch.cat((cos, sin), -1)
    assert got.device == musa and got.is_contiguous()
    assert got.shape == (capacity, 128) and torch.isfinite(got).all()
    assert_bytes(got, expected, f"Megatron cache capacity={capacity}, dtype={dtype}")


def test_cache_mathematical_reference(dtype, musa):
    got = build_cos_sin_cache(18, dtype=dtype, device=musa).cpu().double()
    inverse = 1.0 / (10_000_000 ** (torch.arange(0, 128, 2, dtype=torch.float64) / 128))
    angles = torch.outer(torch.arange(18, dtype=torch.float64), inverse)
    expected = torch.cat((angles.cos(), angles.sin()), -1)
    tol = 2e-6 if dtype == torch.float32 else 4e-3
    torch.testing.assert_close(got, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("tokens", TOKENS)
def test_forward_accuracy(tokens, cache, dtype, musa, assert_bytes):
    q, k = inputs(tokens, dtype, musa)
    # Cover the top of the full cache, not just the prefix used by the benchmark.
    positions = torch.arange(262400 - tokens, 262400, device=musa)
    before = (q.clone(), k.clone(), positions.clone())
    cache_rows = cache[positions].clone()
    out_q, out_k = rope_forward(positions, q, cache, key=k)
    for name, actual, x in (("q", out_q, q), ("k", out_k, k)):
        assert actual.shape == x.shape and actual.dtype == dtype and actual.device == musa
        assert torch.isfinite(actual).all()
        expected = reference(x, positions, cache)
        tol = 2e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(actual.cpu().float(), expected, atol=tol, rtol=tol,
                                   msg=f"{name}, T={tokens}, dtype={dtype}, seed=0")
        assert_bytes(actual, expected.to(dtype), f"FP32 arithmetic, single cast: {name}, T={tokens}")
    for a, b in zip((q, k, positions), before):
        assert_bytes(a, b, "input unchanged")
    assert_bytes(cache[positions], cache_rows, "cache unchanged")
    assert len({t.untyped_storage().data_ptr() for t in (q, k, cache, out_q, out_k)}) == 5


@pytest.mark.parametrize("tokens", [1, 7, 31, 33, 129])
@pytest.mark.parametrize("heads", [(1, 1), (5, 3)])
def test_tail_heads_and_flattened_layout(tokens, heads, cache, dtype, musa, assert_bytes):
    q, k = inputs(tokens, dtype, musa, heads, seed=1)
    positions = torch.arange(tokens, device=musa) % 3
    shaped = rope_forward(positions, q, cache, key=k)
    flat = rope_forward(positions, q.flatten(1), cache, key=k.flatten(1))
    for a, b, x in zip(shaped, flat, (q, k)):
        assert_bytes(a, b.reshape(a.shape), "flattened layout")
        assert_bytes(a, reference(x, positions, cache).to(dtype), "masked tails")


def test_rotation_orientation(dtype, musa, assert_bytes):
    q, k = inputs(1, dtype, musa, heads=(1, 1), seed=7)
    # Exact quarter-turn distinguishes Neox halves from adjacent-pair rotation.
    synthetic = torch.cat((torch.zeros(1, 64), torch.ones(1, 64)), -1).to(musa, dtype)
    actual = rope_forward(torch.zeros(1, device=musa, dtype=torch.int64), q, synthetic, key=k)
    for out, x in zip(actual, (q, k)):
        assert_bytes(out, torch.cat((-x[..., 64:], x[..., :64]), -1), "Neox orientation")


@pytest.mark.parametrize("invalid", ["shape", "cache_shape", "positions_dtype", "noncontiguous", "dtype", "grad"])
def test_input_contract(invalid, cache, dtype, musa):
    q, k = inputs(8, dtype, musa)
    positions = torch.arange(8, device=musa)
    error = ValueError
    if invalid == "shape":
        q = q[..., :64].contiguous()
    elif invalid == "cache_shape":
        cache = cache[:, :64].contiguous()
    elif invalid == "positions_dtype":
        positions = positions.float()
    elif invalid == "noncontiguous":
        q = q.transpose(0, 1)
    elif invalid == "dtype":
        k = k.to(torch.float32 if dtype == torch.bfloat16 else torch.bfloat16)
    else:
        q.requires_grad_(True)
        error = RuntimeError
    with pytest.raises(error):
        rope_forward(positions, q, cache, key=k)


@pytest.mark.parametrize("kwargs", [
    {"max_position_embeddings": 0}, {"rotary_dim": 127},
    {"rotary_base": 0}, {"rotary_base": float("nan")}, {"device": "cpu"},
])
def test_invalid_cache_configuration(kwargs):
    with pytest.raises(ValueError):
        build_cos_sin_cache(**kwargs)
