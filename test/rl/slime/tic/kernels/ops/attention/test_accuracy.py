"""MATE batch-invariant attention accuracy tests against CPU FP64 reference."""

import pytest
import torch

CASES = [
    ([1], [1], 16, (32, 4)),
    ([1, 1], [127, 129], 16, (32, 4)),
    ([17, 1], [257, 65], 64, (32, 4)),
    ([129, 17], [129, 17], 64, (32, 4)),
    ([65], [255], 32, (8, 8)),
    ([17], [513], 64, (8, 1)),
]


def suffix(tensor, full_lengths, wanted):
    parts, offset = [], 0
    for full, n in zip(full_lengths, wanted):
        parts.append(tensor[offset + full - n : offset + full])
        offset += full
    return torch.cat(parts).contiguous()


@pytest.mark.parametrize(
    "lengths",
    [[1], [63], [64], [65], [127], [128], [129], [255], [256], [257], [129, 17], [17, 129]],
)
def test_accuracy_varlen_reference(attention, record_property, lengths):
    inputs = attention.random(lengths)
    reference = attention.reference(*inputs, lengths)
    actual = attention.varlen(*inputs, lengths)
    attention.close(
        actual,
        reference,
        f"varlen, lengths={lengths}, seed=731",
        record_property=record_property,
        case=f"varlen {lengths}",
        impl="aligned",
    )


def test_accuracy_uniform_causal(attention):
    q, k, v = attention.random([129])
    q.zero_()
    k.zero_()
    expected = v.float().cumsum(0) / torch.arange(1, 130)[:, None, None]
    expected = expected.repeat_interleave(8, dim=1)
    lse = torch.arange(1, 130).float().log().expand(32, -1)
    attention.close(attention.varlen(q, k, v, [129]), (expected, lse), "varlen/uniform")


def test_contract_varlen_inputs_unchanged(attention):
    inputs = tuple(t.to(attention.device) for t in attention.random([129, 17]))
    before = tuple(t.clone() for t in inputs)
    attention.varlen(*inputs, [129, 17])
    for i, (a, b) in enumerate(zip(inputs, before)):
        attention.bits(a, b, f"varlen, input={i}")


@pytest.mark.parametrize("qlengths,klengths,page,heads", CASES)
def test_accuracy_cache_reference(attention, record_property, qlengths, klengths, page, heads):
    full_q, k, v = attention.random(klengths, heads, seed=731)
    q = suffix(full_q, klengths, qlengths)
    caches, kw, _ = attention.paged(k, v, klengths, page, klengths)
    kw.update(cu_seqlens_q=attention.prefix(qlengths), max_seqlen_q=max(qlengths))
    q_gpu = q.to(attention.device)
    label = f"kvcache, Q={qlengths}, KV={klengths}, page={page}, heads={heads}, seed=731"
    actual = attention.cache(q_gpu, caches, kw)
    attention.close(
        actual,
        attention.reference(q, k, v, qlengths, klengths),
        label,
        record_property=record_property,
        case=f"kvcache Q={qlengths} KV={klengths} p={page}",
        impl="aligned",
    )
    for repeat in range(2):
        attention.same(attention.cache(q_gpu, caches, kw), actual, label + f", repeat={repeat}")


@pytest.mark.parametrize("scale", [128**-0.5, 0.1, 0.5, 0.123457])
def test_accuracy_custom_scale(attention, scale):
    q, k, v = attention.random([129], seed=731)
    q = q[-17:]
    caches, kw, _ = attention.paged(k, v, [129], 64)
    kw.update(cu_seqlens_q=attention.prefix([17]), max_seqlen_q=17, softmax_scale=scale)
    actual = attention.cache(q.to(attention.device), caches, kw)
    attention.close(actual, attention.reference(q, k, v, [17], [129], scale), f"kvcache, scale={scale}")
