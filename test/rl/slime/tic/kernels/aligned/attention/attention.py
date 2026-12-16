"""Aligned MUSA Attention controlled by MATE_ENABLE_BATCH_INVARIANT=1."""

from contextlib import contextmanager
import os

import torch
from mate.mha_interface import flash_attn_varlen_func, flash_attn_with_kvcache


@contextmanager
def _mate_batch_invariant_env():
    prev = os.environ.get("MATE_ENABLE_BATCH_INVARIANT")
    os.environ["MATE_ENABLE_BATCH_INVARIANT"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("MATE_ENABLE_BATCH_INVARIANT", None)
        else:
            os.environ["MATE_ENABLE_BATCH_INVARIANT"] = prev


def attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    return_softmax_lse: bool = True,
    num_splits: int = 1,
):
    """Call MATE flash_attn_varlen_func with MATE_ENABLE_BATCH_INVARIANT=1 and num_splits=1."""
    with _mate_batch_invariant_env():
        return flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            return_softmax_lse=return_softmax_lse,
            num_splits=num_splits,
        )


def attention_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | int | None = None,
    cache_batch_idx: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k_new: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = True,
    return_softmax_lse: bool = True,
    num_splits: int = 1,
):
    """Call MATE flash_attn_with_kvcache with MATE_ENABLE_BATCH_INVARIANT=1 and num_splits=1."""
    with _mate_batch_invariant_env():
        result = flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=cache_batch_idx,
            page_table=page_table,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=cu_seqlens_k_new,
            max_seqlen_q=max_seqlen_q,
            softmax_scale=softmax_scale,
            causal=causal,
            return_softmax_lse=return_softmax_lse,
            num_splits=num_splits,
        )
    if return_softmax_lse and isinstance(result, tuple):
        return result[0], result[1]
    return result


__all__ = ["attention_varlen", "attention_with_kvcache"]
