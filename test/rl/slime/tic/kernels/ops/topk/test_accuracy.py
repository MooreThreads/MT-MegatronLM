"""TOPK accuracy, golden self-checks and interface contracts."""

import math

import pytest
import torch

from kernels.ops.accuracy import assert_aligned_accuracy

ATOL, RTOL = 2e-6, 2e-5


@pytest.mark.parametrize("k, experts", [(7, 80), (8, 128)], ids=["top7", "top8"])
@pytest.mark.parametrize("rows", [9, 33, 257, 1023])
def test_accuracy_random(accuracy_impls, golden_op, musa, record_property, rows, k, experts):
    generator = torch.Generator(device="cpu").manual_seed(0)
    cpu = torch.randn((rows, experts), generator=generator).bfloat16()
    expected, expected_ids = golden_op(cpu, k)
    assert expected.device.type == "cpu" and expected.dtype == torch.float64
    assert expected_ids.device.type == "cpu" and expected_ids.dtype == torch.int64
    x = cpu.to(musa)
    errors = {}
    for implementation, op in accuracy_impls:
        with torch.no_grad():
            weights, indices = op(x, k)
        context = f"{implementation}, shape={tuple(cpu.shape)}, BF16, K={k}, seed=0"
        assert weights.shape == indices.shape == expected.shape == (rows, k), context
        assert weights.device == indices.device == musa, context
        assert weights.dtype == (
            torch.bfloat16 if implementation == "megatron" else torch.float32
        ), context
        assert indices.dtype == (
            torch.int64 if implementation == "megatron" else torch.int32
        ), context
        assert torch.equal(x.cpu().view(torch.uint8), cpu.view(torch.uint8)), context
        actual, ids = weights.cpu().double(), indices.cpu().long()
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), context
        assert (actual >= 0).all() and (actual <= 1).all(), context
        assert ((ids >= 0) & (ids < experts)).all(), context
        assert (ids.sort(dim=1).values.diff(dim=1) != 0).all(), context
        assert (actual[:, :-1] >= actual[:, 1:]).all(), context
        # Rank-wise values and discrete routing are separate measurements.
        # Do not reorder, replace or cast native outputs before recording their dtype.
        diff = (actual - expected).abs()
        mean_diff, max_diff = diff.mean().item(), diff.max().item()
        errors[implementation] = (mean_diff, max_diff)
        record_property("topk_error", {
            "implementation": implementation, "input_shape": tuple(cpu.shape),
            "case": "random", "seed": 0, "output": "weights",
            "shape": tuple(weights.shape), "dtype": str(weights.dtype),
            "id_dtype": str(indices.dtype), "elements": diff.numel(),
            "mean_abs_diff": mean_diff, "max_abs_diff": max_diff,
            "id_slot_mismatches": (ids != expected_ids).sum().item(),
            "id_set_mismatch_rows": (
                ids.sort(dim=1).values != expected_ids.sort(dim=1).values
            ).any(dim=1).sum().item(),
        })
    assert_aligned_accuracy(f"topk shape={tuple(cpu.shape)}, K={k}, seed=0", "weights", errors)


@pytest.mark.parametrize("k, experts", [(7, 80), (8, 128)], ids=["top7", "top8"])
@pytest.mark.parametrize("rows", [9, 33, 257, 1023])
def test_golden_random(golden_op, rows, k, experts):
    cpu = torch.randn(
        (rows, experts), generator=torch.Generator(device="cpu").manual_seed(0)
    ).bfloat16()
    weights, indices = golden_op(cpu, k)
    assert weights.device.type == indices.device.type == "cpu"
    assert weights.dtype == torch.float64 and indices.dtype == torch.int64
    expected_weights, expected_indices = [], []
    for logits in cpu.tolist():
        chosen = sorted(range(experts), key=lambda i: (-logits[i], i))[:k]
        # Top-7 keeps the full denominator. Top-8 renormalizes over selected logits.
        peak = max(logits)
        denominator = logits if k == 7 else [logits[i] for i in chosen]
        total = math.fsum(math.exp(value - peak) for value in denominator)
        expected_weights.append([math.exp(logits[i] - peak) / total for i in chosen])
        expected_indices.append(chosen)
    assert torch.equal(indices, torch.tensor(expected_indices, dtype=torch.int64))
    torch.testing.assert_close(
        weights, torch.tensor(expected_weights, dtype=torch.float64),
        atol=2e-15, rtol=2e-15,
    )
    # Detect a FP32 round trip even when the public return dtype says FP64.
    assert not torch.equal(weights, weights.float().double())


def _random(rows, seed=2231):
    return torch.randn((rows, 128), generator=torch.Generator().manual_seed(seed)).bfloat16()


def _reference(logits):
    # Rank rounded FP32 probabilities, NOT logits: rounding can create new ties.
    scores = torch.softmax(logits.float(), dim=-1)
    ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :8]
    selected = scores.gather(1, ids)
    weights = selected / selected.sum(dim=-1, keepdim=True)
    return weights, ids.to(torch.int32)


def _bytes_equal(actual, expected, context):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, context
    a = actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    b = expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    mismatch = (a != b).nonzero().flatten()
    if mismatch.numel():
        pytest.fail(f"{context}: byte_mismatches={mismatch.numel()}, "
                    f"first_byte={mismatch[0].item()}")


def _close(actual, expected, context):
    difference = (actual.double() - expected.double()).abs()
    bad = difference > ATOL + RTOL * expected.double().abs()
    indices = bad.nonzero()
    detail = (f"{context}: max_abs_diff={difference.max().item():.9g}, "
              f"out_of_tolerance={bad.sum().item()}, "
              f"first_index={indices[0].tolist() if len(indices) else None}")
    torch.testing.assert_close(actual.double(), expected.double(), atol=ATOL, rtol=RTOL, msg=detail)


def _run(op, musa, cpu):
    assert cpu.dtype == torch.bfloat16 and cpu.ndim == 2 and cpu.shape[1] == 128
    x = cpu.to(musa).contiguous()
    weights = torch.full((len(cpu), 8), float("nan"), dtype=torch.float32, device=musa)
    ids = torch.full((len(cpu), 8), -1, dtype=torch.int32, device=musa)
    pointers = (weights.data_ptr(), ids.data_ptr())
    weights, ids = op(x, 8, out=(weights, ids))
    assert (weights.data_ptr(), ids.data_ptr()) == pointers
    assert weights.device == ids.device == musa
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert weights.shape == ids.shape == (len(cpu), 8)
    _bytes_equal(x.cpu(), cpu, "input must remain unchanged")
    w, i = weights.cpu(), ids.cpu()
    assert torch.isfinite(w).all() and (w >= 0).all()
    assert ((i >= 0) & (i < 128)).all()
    if len(cpu):
        assert (i.sort(dim=1).values.diff(dim=1) != 0).all(), "IDs must be unique"
        assert (w[:, :-1] >= w[:, 1:]).all(), "weights must be descending"
        torch.testing.assert_close(w.sum(1), torch.ones(len(cpu)), atol=2e-6, rtol=0)
    return w, i


def _accuracy(op, musa, cpu, context):
    actual, ids = _run(op, musa, cpu)
    expected, ref_ids = _reference(cpu)
    _bytes_equal(ids, ref_ids, context + ", stable score-ordered IDs")
    if len(cpu):
        _close(actual, expected, context + ", FP32 softmax reference")
        # A separate high-precision value check, conditional on the verified IDs.
        fp64_weights = cpu.double().gather(1, ref_ids.long()).softmax(dim=1)
        _close(actual, fp64_weights, context + ", FP64 selected-weight reference")
    return actual, ids


def _pattern(name, rows):
    if name == "random":
        return _random(rows)
    if name == "repeated":
        gen = torch.Generator().manual_seed(29)
        return torch.randint(-3, 4, (rows, 128), generator=gen).bfloat16()
    if name in ("zeros", "signed_zero"):
        x = torch.zeros((rows, 128), dtype=torch.bfloat16)
        if name == "signed_zero":
            x[:, ::2] = -0.0
        return x
    if name in ("near_zero", "underflow"):
        scale = 1e-10 if name == "near_zero" else 128.0
        return (torch.arange(128).float() * scale).bfloat16().repeat(rows, 1)
    if name == "wide":
        return (_random(rows).float() * 32).bfloat16()
    if name == "finite_extremes":
        x = torch.full((rows, 128), -torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
        x[:, -1] = torch.finfo(torch.bfloat16).max
        return x
    if name == "fallback":
        x = torch.full((rows, 128), -128.0, dtype=torch.bfloat16)
        x[:, :2] = torch.tensor([0.0, -1.0], dtype=torch.bfloat16)
        return x
    raise ValueError(name)


@pytest.mark.parametrize("rows", [0, 1, 8, 16, 31, 32, 33, 128, 512, 1024, 4095, 4096, 4097, 131072])
@pytest.mark.parametrize("seed", [0, 2231])
def test_accuracy_aligned_random(topk_op, musa, rows, seed):
    _accuracy(topk_op, musa, _random(rows, seed), f"T={rows}, seed={seed}, BF16")


@pytest.mark.parametrize("pattern", ["zeros", "signed_zero", "repeated", "near_zero", "underflow",
                                     "wide", "finite_extremes", "fallback"])
@pytest.mark.parametrize("rows", [33, 4097])
def test_accuracy_special_values(topk_op, musa, rows, pattern):
    _accuracy(topk_op, musa, _pattern(pattern, rows), f"T={rows}, pattern={pattern}, seed=29/2231")


@pytest.mark.parametrize("gap", [2.75, 2.765625, 2.78125, 2.796875, 4.0])
@pytest.mark.parametrize("rows", [33, 4097])
def test_accuracy_compaction_boundary(topk_op, musa, rows, gap):
    x = torch.full((rows, 128), -128.0, dtype=torch.bfloat16)
    x[:, :7] = 0
    x[:, -1] = gap
    _accuracy(topk_op, musa, x, f"T={rows}, exact compaction interval gap={gap}")


@pytest.mark.parametrize("pattern", ["near_zero", "underflow"])
def test_accuracy_softmax_created_ties(topk_op, musa, pattern):
    x = _pattern(pattern, 33)
    ref_weights, ref_ids = _reference(x)
    logit_ids = x.float().argsort(dim=1, descending=True, stable=True)[:, :8].int()
    assert not torch.equal(ref_ids, logit_ids), "Case must distinguish score order from logit order"
    if pattern == "near_zero":
        assert torch.equal(ref_ids, torch.arange(8, dtype=torch.int32).expand(33, -1))
    else:
        assert torch.equal(ref_ids, torch.tensor([127, 0, 1, 2, 3, 4, 5, 6], dtype=torch.int32).expand(33, -1))
    weights, ids = _run(topk_op, musa, x)
    _bytes_equal(ids, ref_ids, pattern + ", exact tie IDs")
    _close(weights, ref_weights, pattern)


@pytest.mark.parametrize("rows", [33, 4097])
def test_contract_offset_buffers_and_reuse(topk_op, musa, rows):
    x_storage = torch.full((rows * 128 + 2,), 42, dtype=torch.bfloat16, device=musa)
    w_storage = torch.full((rows * 8 + 2,), 42, dtype=torch.float32, device=musa)
    i_storage = torch.full((rows * 8 + 2,), -999, dtype=torch.int32, device=musa)
    x, w, i = (x_storage[1:-1].view(rows, 128), w_storage[1:-1].view(rows, 8),
               i_storage[1:-1].view(rows, 8))
    assert all(t.is_contiguous() and t.storage_offset() == 1 for t in (x, w, i))
    pointers = (w.data_ptr(), i.data_ptr())
    for seed in (61, 67):
        cpu = _random(rows, seed)
        x.copy_(cpu)
        w.fill_(float("nan"))
        i.fill_(-1)
        w, i = topk_op(x, 8, out=(w, i))
        assert (w.data_ptr(), i.data_ptr()) == pointers
        rw, ri = _reference(cpu)
        _bytes_equal(i, ri, f"offset outputs, T={rows}, seed={seed}")
        _close(w.cpu(), rw, f"offset outputs, T={rows}, seed={seed}")
        _bytes_equal(x, cpu, "unaligned input unchanged")
        for storage, sentinel in ((x_storage, 42), (w_storage, 42), (i_storage, -999)):
            assert storage[0].item() == storage[-1].item() == sentinel


@pytest.mark.parametrize("invalid", ["logit_dtype", "logit_rank", "experts", "weights_shape", "ids_shape",
                                     "weights_dtype", "ids_dtype", "logit_stride", "weights_stride",
                                     "ids_stride", "cpu_weight", "rows_zero", "rows_nonpower", "warps",
                                     "rows_nondefault", "warps_nondefault", "score_order"])
def test_contract_invalid_arguments(topk_op, musa, invalid):
    x = _random(7).to(musa)
    w = torch.empty((7, 8), dtype=torch.float32, device=musa)
    i = torch.empty((7, 8), dtype=torch.int32, device=musa)
    options = {}
    if invalid == "logit_dtype":
        x = x.float()
    elif invalid == "logit_rank":
        x = x.unsqueeze(0)
    elif invalid == "experts":
        x = x[:, :127].contiguous()
    elif invalid == "weights_shape":
        w = w[:, :7].contiguous()
    elif invalid == "ids_shape":
        i = i[:, :7].contiguous()
    elif invalid == "weights_dtype":
        w = w.bfloat16()
    elif invalid == "ids_dtype":
        i = i.long()
    elif invalid.endswith("_stride"):
        if invalid == "logit_stride":
            x = torch.empty((7, 256), dtype=x.dtype, device=musa)[:, ::2]
        elif invalid == "weights_stride":
            w = torch.empty((7, 16), dtype=w.dtype, device=musa)[:, ::2]
        else:
            i = torch.empty((7, 16), dtype=i.dtype, device=musa)[:, ::2]
    elif invalid == "cpu_weight":
        w = w.cpu()
    else:
        options = {
            "rows_zero": {"rows": 0},
            "rows_nonpower": {"rows": 3},
            "warps": {"warps": 3},
            "rows_nondefault": {"rows": 16},
            "warps_nondefault": {"warps": 4},
            "score_order": {"score_order": False},
        }[invalid]
    with pytest.raises(TypeError if options else ValueError):
        topk_op(x, 8, out=(w, i), **options)

