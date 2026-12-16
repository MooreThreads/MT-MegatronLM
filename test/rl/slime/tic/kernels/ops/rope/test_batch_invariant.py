"""ROPE repeat, batch and layout invariance checks."""

import pytest
import torch

from kernels.aligned.rope.rope import build_cos_sin_cache, rope_forward

from .test_accuracy import inputs


def test_cache_repeat_and_zero_position(cache, dtype, musa, assert_bytes):
    other = build_cos_sin_cache(dtype=dtype, device=musa)
    assert_bytes(cache, other, "cache repeat")
    assert_bytes(cache[0].cpu(), torch.cat((torch.ones(64), torch.zeros(64))).to(dtype), "position zero")


@pytest.mark.parametrize("tokens", [8, 32, 33, 512, 16384])
def test_batch_position_invariance(tokens, cache, dtype, musa, assert_bytes):
    target_q, target_k = inputs(1, dtype, musa, seed=2)
    target_pos = torch.tensor([262399], device=musa)
    expected = rope_forward(target_pos, target_q, cache, key=target_k)
    for seed in (3, 4):
        q, k = inputs(tokens, dtype, musa, seed=seed)
        for row in sorted({0, tokens // 2, tokens - 1}):
            positions = torch.arange(tokens, device=musa)
            q[row:row + 1], k[row:row + 1], positions[row] = target_q, target_k, 262399
            actual = rope_forward(positions, q, cache, key=k)
            for a, b in zip(actual, expected):
                assert_bytes(a[row:row + 1], b, f"T={tokens}, row={row}, neighbors={seed}")


def test_repeat_permutation_and_split(cache, dtype, musa, assert_bytes):
    q, k = inputs(129, dtype, musa, seed=5)
    positions = torch.arange(129, device=musa).remainder(17)
    expected = rope_forward(positions, q, cache, key=k)
    for _ in range(9):
        for a, b in zip(rope_forward(positions, q, cache, key=k), expected):
            assert_bytes(a, b, "repeat")
    order = torch.randperm(129, generator=torch.Generator().manual_seed(6)).to(musa)
    inverse = order.argsort()
    permuted = rope_forward(positions[order], q[order], cache, key=k[order])
    pieces = [rope_forward(positions[a:b], q[a:b], cache, key=k[a:b])
              for a, b in [(0, 8), (8, 40), (40, 129)]]
    for i in range(2):
        assert_bytes(permuted[i][inverse], expected[i], "permutation")
        assert_bytes(torch.cat([part[i] for part in pieces]), expected[i], "split across block switch")
