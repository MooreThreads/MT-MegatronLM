"""TOPK repeat, batch and layout invariance checks."""

import pytest
import torch
import triton

from .test_accuracy import _accuracy, _bytes_equal, _pattern, _random, _run


@pytest.mark.parametrize("rows", [33, 4097])
def test_invariance_repeat(topk_op, musa, rows):
    x = _random(rows, seed=31)
    expected = _run(topk_op, musa, x)
    for repeat in range(1, 10):
        for actual, ref in zip(_run(topk_op, musa, x), expected):
            _bytes_equal(actual, ref, f"T={rows}, seed=31, repeat={repeat}")


@pytest.mark.parametrize("rows", [1, 8, 32, 33, 128, 4095, 4096, 4097, 131072])
def test_invariance_batch_position(topk_op, musa, rows):
    probe = _random(1, seed=37)
    expected = _run(topk_op, musa, probe)
    for position in sorted({0, rows // 2, rows - 1}):
        x = _random(rows, seed=41 + position)
        x[position] = probe[0]
        outputs = _run(topk_op, musa, x)
        for actual, ref in zip(outputs, expected):
            _bytes_equal(actual[position:position + 1], ref, f"T={rows}, pos={position}, probe_seed=37")


@pytest.mark.parametrize("rows", [33, 4097, 8193])
def test_invariance_mixed_fallback_neighbors(topk_op, musa, rows):
    probes = torch.cat([_random(1, 43), _pattern("fallback", 1), _pattern("near_zero", 1)])
    expected = [_run(topk_op, musa, probe[None, :]) for probe in probes]
    for background in ("random", "fallback"):
        x = _pattern(background, rows)
        positions = [0, 1, rows - 1]
        x[positions] = probes
        outputs = _run(topk_op, musa, x)
        for position, reference in zip(positions, expected):
            for actual, ref in zip(outputs, reference):
                _bytes_equal(actual[position:position + 1], ref,
                             f"T={rows}, pos={position}, neighbors={background}")


@pytest.mark.parametrize("chunk", [3, 7, 16, 33, 64])
def test_invariance_permutation_padding_chunks(topk_op, musa, chunk):
    x = _random(131, seed=47)
    x[0] = _pattern("near_zero", 1)[0]
    x[1] = _pattern("fallback", 1)[0]
    expected = _run(topk_op, musa, x)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(53))
    permuted = _run(topk_op, musa, x[perm])
    padded = _run(topk_op, musa, torch.cat([_random(3, 59), x, _pattern("fallback", 4097)]))
    pieces = [_run(topk_op, musa, part) for part in x.split(chunk)]
    joined = tuple(torch.cat(parts) for parts in zip(*pieces))
    for j in range(2):
        _bytes_equal(permuted[j][perm.argsort()], expected[j], f"permutation, chunk={chunk}")
        _bytes_equal(padded[j][3:134], expected[j], f"padding, chunk={chunk}")
        _bytes_equal(joined[j], expected[j], f"split, chunk={chunk}")


