"""MATE batch-invariant attention repeat, batch-composition, and paging invariance tests."""

import pytest
import torch

from .test_accuracy import suffix


@pytest.mark.parametrize("length", [65, 129, 257])
def test_invariance_varlen_repeat(attention, length):
    inputs = attention.random([length, 17], seed=907)
    expected = attention.varlen(*inputs, [length, 17])
    for repeat in range(1, 5):
        attention.same(
            attention.varlen(*inputs, [length, 17]),
            expected,
            f"varlen, lengths={[length, 17]}, repeat={repeat}, seed=907",
        )


@pytest.mark.parametrize("lengths", [[129, 17], [17, 129], [65, 129, 17]])
def test_invariance_varlen_batch_isolation(attention, lengths):
    q, k, v = attention.random(lengths, seed=907)
    batched = attention.varlen(q, k, v, lengths)
    offset = 0
    for idx, n in enumerate(lengths):
        single = attention.varlen(
            q[offset : offset + n],
            k[offset : offset + n],
            v[offset : offset + n],
            [n],
        )
        attention.same(
            (batched[0][offset : offset + n], batched[1][:, offset : offset + n]),
            single,
            f"varlen batch isolation lengths={lengths}, seq={idx}",
        )
        offset += n


@pytest.mark.parametrize("page", [16, 32, 64, 128])
def test_invariance_kvcache_physical_pages(attention, page):
    full_q, k, v = attention.random([257, 129], seed=907)
    q = suffix(full_q, [257, 129], [17, 1]).to(attention.device)
    results = []
    for seed in (731, 907):
        caches, kw, _ = attention.paged(k, v, [257, 129], page, seed=seed)
        kw.update(cu_seqlens_q=attention.prefix([17, 1]), max_seqlen_q=17)
        results.append(attention.cache(q, caches, kw))
    attention.same(results[0], results[1], f"kvcache, page={page}, physical permutation")


def test_invariance_kvcache_batch_isolation(attention):
    lengths, qlengths, page = [257, 129], [17, 1], 64
    full_q, k, v = attention.random(lengths, seed=907)
    q = suffix(full_q, lengths, qlengths)
    caches, kw, _ = attention.paged(k, v, lengths, page, seed=731)
    kw_batch = dict(kw, cu_seqlens_q=attention.prefix(qlengths), max_seqlen_q=max(qlengths))
    batched = attention.cache(q.to(attention.device), caches, kw_batch)

    q_off = 0
    for row, (ql, kl) in enumerate(zip(qlengths, lengths)):
        kw_single = dict(
            cache_seqlens=kw["cache_seqlens"][row : row + 1],
            page_table=kw["page_table"][row : row + 1],
            cu_seqlens_q=attention.prefix([ql]),
            max_seqlen_q=ql,
            causal=True,
            return_softmax_lse=True,
            num_splits=1,
        )
        single = attention.cache(q[q_off : q_off + ql].to(attention.device), caches, kw_single)
        attention.same(
            (batched[0][q_off : q_off + ql], batched[1][:, q_off : q_off + ql]),
            single,
            f"kvcache batch isolation row={row}",
        )
        q_off += ql
