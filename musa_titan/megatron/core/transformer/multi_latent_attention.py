"""Function-level patch for aligned packed THD MLA."""

import os
from functools import wraps

import torch
from torch.autograd.function import once_differentiable

from musa_titan.utils.patching import replace_attr

from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.transformer import multi_latent_attention as module
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.multi_latent_attention import MLASelfAttention, MultiLatentAttention

try:
    from mate.flash_attention.backward import flashattn_varlen_bwd_interface
    from mate.mha_interface import flash_attn_with_kvcache

    have_mate_mla = True
except ImportError:
    have_mate_mla = False


_DEFAULT_PAGE_SIZE = 64


def _apply_kv_up_proj_norm(attention, kv_compressed: torch.Tensor) -> torch.Tensor:
    """Normalize compressed KV with the fused up-projection norm parameters when skipping KV expansion."""
    proj = attention.linear_kv_up_proj
    if not isinstance(attention.kv_layernorm, IdentityOp) or not isinstance(
        proj, module.TELayerNormColumnParallelLinear
    ):
        return kv_compressed

    # HACK(@dinglei): for rl align
    # Skipping the fused KV up-projection also skips its normalization.
    # Reuse its parameters so gradients still reach the original weights.
    norm = getattr(proj, "_musa_titan_kv_norm", None)
    if norm is None or norm.weight is not proj.layer_norm_weight:
        norm = TENorm(config=proj.config, hidden_size=proj.in_features, eps=proj.eps)
        norm.weight = proj.layer_norm_weight
        if proj.layer_norm_bias is not None:
            norm.bias = proj.layer_norm_bias
        # Avoid registering the same parameters twice in state_dict.
        object.__setattr__(proj, "_musa_titan_kv_norm", norm)
    return norm(kv_compressed)
    # HACK END


def _build_paged_kv_cache(
    k_pe: torch.Tensor,
    c_kv: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    page_size: int = _DEFAULT_PAGE_SIZE,
):
    """Pack k_pe and c_kv into per-sequence pages and return the page table and sequence lengths."""
    device = k_pe.device
    seqlens = cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
    batch = seqlens.numel()
    # HACK(@dinglei): for rl align
    # SGLang's paged attention indexes each sequence from the start of a page.
    # Round up per sequence so the next one starts on a fresh page.
    pages_per_seq = (seqlens + (page_size - 1)) // page_size
    max_pages = int(pages_per_seq.max().item()) if batch > 0 else 0
    total_pages = int(pages_per_seq.sum().item()) if batch > 0 else 0

    page_starts = torch.cumsum(pages_per_seq, dim=0, dtype=torch.int32) - pages_per_seq
    page_offsets = torch.arange(max_pages, device=device, dtype=torch.int32)
    page_table = (page_starts[:, None] + page_offsets[None, :]).clamp_(
        max=max(total_pages - 1, 0)
    ).contiguous()

    k_pages = k_pe.new_zeros((total_pages, page_size, *k_pe.shape[1:]))
    v_pages = c_kv.new_zeros((total_pages, page_size, *c_kv.shape[1:]))

    total_tokens = k_pe.shape[0]
    if total_tokens > 0:
        seqlens_l = seqlens.long()
        seq_ids = torch.repeat_interleave(torch.arange(batch, device=device), seqlens_l, output_size=total_tokens)
        token_starts = torch.repeat_interleave(cu_seqlens_kv[:-1].long(), seqlens_l, output_size=total_tokens)
        pos_in_seq = torch.arange(total_tokens, device=device) - token_starts
        phys_slot = (page_starts.long()[seq_ids] + pos_in_seq // page_size) * page_size + (
            pos_in_seq % page_size
        )
        k_pages.view(-1, *k_pe.shape[1:]).index_copy_(0, phys_slot, k_pe)
        v_pages.view(-1, *c_kv.shape[1:]).index_copy_(0, phys_slot, c_kv)

    return k_pages, v_pages, page_table, seqlens.contiguous()
    # HACK END


class _AbsorbedMLAMQAAttention(torch.autograd.Function):
    """MQA forward with MHA-shaped backward for packed THD MLA."""

    @staticmethod
    def forward(
        ctx,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        c_kv: torch.Tensor,
        k_pe: torch.Tensor,
        kv_up_weight: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_kv: int,
        softmax_scale: float,
    ):
        if not have_mate_mla:
            raise ImportError("Aligned MLA requires MATE forward and backward kernels.")

        num_heads, d_nope = q_nope.shape[1], q_nope.shape[2]
        d_lora = c_kv.shape[-1]
        d_v = kv_up_weight.shape[0] // num_heads - d_nope

        # HACK(@dinglei): for rl align
        # Match SGLang's BMM order and weight layouts. Apply the key projection
        # to q_nope and the value projection to the attention output so all
        # heads can attend to the same compressed KV cache.
        w_view = kv_up_weight.view(num_heads, d_nope + d_v, d_lora)
        w_kc = w_view[:, :d_nope, :].transpose(1, 2).contiguous().transpose(1, 2)
        w_vc = w_view[:, d_nope:, :].contiguous().transpose(1, 2)

        q_absorbed = torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1).contiguous()
        k_pages, v_pages, page_table, cache_seqlens = _build_paged_kv_cache(
            k_pe.contiguous(), c_kv.unsqueeze(1).contiguous(), cu_seqlens_kv
        )

        # The RoPE pair (q, k_cache) and latent pair (qv, v_cache) both
        # contribute to the scores. The kernel also uses v_cache as the values.
        o_latent, softmax_lse, *_ = flash_attn_with_kvcache(
            q=q_pe.contiguous(),
            k_cache=k_pages,
            v_cache=v_pages,
            qv=q_absorbed,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            softmax_scale=softmax_scale,
            causal=True,
            scheduler_metadata=None,
            num_splits=1,
            pack_gqa=None,
            return_softmax_lse=True,
        )
        out = torch.bmm(o_latent.transpose(0, 1), w_vc).transpose(0, 1).contiguous()
        # HACK END

        ctx.save_for_backward(
            q_nope, q_pe, c_kv, k_pe, kv_up_weight, out, softmax_lse, cu_seqlens_q, cu_seqlens_kv
        )
        ctx.meta = (max_seqlen_q, max_seqlen_kv, softmax_scale, d_v)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        if not have_mate_mla:
            raise ImportError("Aligned MLA requires MATE forward and backward kernels.")

        q_nope, q_pe, c_kv, k_pe, kv_up_weight, out, softmax_lse, cu_q, cu_kv = ctx.saved_tensors
        max_seqlen_q, max_seqlen_kv, softmax_scale, d_v = ctx.meta
        t, num_heads, d_nope = q_nope.shape

        # HACK(@dinglei): for rl align
        # Rebuild per-head K and V only for the MHA backward kernel. Reuse the
        # output and softmax log-sum-exp from the paged MQA forward pass.
        kv = torch.matmul(c_kv, kv_up_weight.t()).view(t, num_heads, d_nope + d_v)
        k_nope, v = torch.split(kv, [d_nope, d_v], dim=-1)
        q = torch.cat((q_nope, q_pe), dim=-1).contiguous()
        k = torch.cat((k_nope, k_pe.expand(-1, num_heads, -1)), dim=-1).contiguous()

        dq, dk, dv = flashattn_varlen_bwd_interface(
            q,
            k,
            v.contiguous(),
            out.contiguous(),
            dout.contiguous(),
            softmax_lse.contiguous(),
            max_seqlen_q,
            max_seqlen_kv,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_kv,
            is_causal=True,
            smscale=softmax_scale,
            is_bhsd=False,
            deterministic=False,
            backend="auto",
        )

        dq_nope, dq_pe = torch.split(dq, [d_nope, q_pe.shape[-1]], dim=-1)
        dk_nope, dk_pe_exp = torch.split(dk, [d_nope, k_pe.shape[-1]], dim=-1)

        # All heads share one RoPE key, so sum their gradient contributions
        # to recover the gradient of the original single-head tensor.
        dk_pe = dk_pe_exp.sum(dim=1, keepdim=True)

        # Restore the per-head [K_nope | V] layout of the KV up-projection
        # to compute gradients for both its input and its weight.
        dkv = torch.cat((dk_nope, dv), dim=-1).reshape(t, num_heads * (d_nope + d_v))
        dc_kv = torch.matmul(dkv, kv_up_weight) if ctx.needs_input_grad[2] else None
        dkv_up_weight = torch.matmul(dkv.t(), c_kv) if ctx.needs_input_grad[4] else None
        # HACK END

        return (
            dq_nope.contiguous(),
            dq_pe.contiguous(),
            dc_kv,
            dk_pe.contiguous(),
            dkv_up_weight,
            None,
            None,
            None,
            None,
            None,
        )


@wraps(MLASelfAttention.get_query_key_value_tensors)
def _get_query_key_value_tensors(*args, **kwargs):
    if os.getenv("USE_RL_ALIGNED_ATTENTION") == "1":
        self, hidden_states = args[:2]
        packed_seq_params = args[4]

        cfg = self.config
        # HACK(@dinglei): for rl align
        # Keep the shared RoPE key separate from the KV latent so only the
        # positional channels are rotated before SGLang-style absorbed attention.
        q_compressed, kv_combined = self._qkv_down_projection(hidden_states)
        q_compressed = q_compressed.squeeze(1)
        kv_compressed, k_pe = kv_combined.squeeze(1).split(
            [cfg.kv_lora_rank, cfg.qk_pos_emb_head_dim], dim=-1
        )
        query, _ = self.linear_q_proj(q_compressed)
        kv_compressed = self.kv_layernorm(kv_compressed)
        c_kv = _apply_kv_up_proj_norm(self, kv_compressed)
        query = query.view(query.size(0), self.num_attention_heads_per_partition, self.q_head_dim)
        q_nope, q_pe = query.split([cfg.qk_head_dim, cfg.qk_pos_emb_head_dim], dim=-1)

        seq_len = self.rotary_pos_emb.get_rotary_seq_len(None, None, hidden_states, cfg, packed_seq_params)
        cos, sin = self.rotary_pos_emb.get_cached_cos_sin(seq_len, dtype=q_pe.dtype, packed_seq=True)
        # YaRN already applies mscale and duplicates the frequencies. Take one
        # copy of each half to build the [cos | sin] cache for interleaved RoPE.
        half = cfg.qk_pos_emb_head_dim // 2
        cache = torch.cat((cos[:, 0, 0, :half], sin[:, 0, 0, :half]), dim=-1)

        q_pe = module.apply_rotary_pos_emb(
            q_pe, cache, cfg, cu_seqlens=packed_seq_params.cu_seqlens_q, mla_rotary_interleaved=True,
        )
        k_pe = module.apply_rotary_pos_emb(
            k_pe.unsqueeze(1), cache, cfg, cu_seqlens=packed_seq_params.cu_seqlens_kv, mla_rotary_interleaved=True,
        )
        return torch.cat((q_nope, q_pe), dim=-1), k_pe, c_kv, q_compressed, kv_compressed
        # HACK END
    else:  # upstream implementation
        return _get_query_key_value_tensors.__wrapped__(*args, **kwargs)


@wraps(MultiLatentAttention._run_core_attention)
def _run_core_attention(*args, **kwargs):
    if os.getenv("USE_RL_ALIGNED_ATTENTION") == "1":
        self, query, key, value = args[:4]
        packed_seq_params = kwargs["packed_seq_params"]

        cfg = self.config
        q_nope, q_pe = torch.split(query, [cfg.qk_head_dim, cfg.qk_pos_emb_head_dim], dim=-1)
        # HACK(@dinglei): for rl align
        # Megatron passes the shared RoPE key as key and the normalized KV latent
        # as value. Pass the projection weight explicitly so autograd tracks it.
        core_attn_out = _AbsorbedMLAMQAAttention.apply(
            q_nope,
            q_pe,
            value,
            key,
            self.linear_kv_up_proj.weight,
            packed_seq_params.cu_seqlens_q,
            packed_seq_params.cu_seqlens_kv,
            packed_seq_params.max_seqlen_q,
            packed_seq_params.max_seqlen_kv,
            self.softmax_scale,
        )
        return core_attn_out.reshape(core_attn_out.size(0), 1, -1)
        # HACK END
    else:  # upstream implementation
        return _run_core_attention.__wrapped__(*args, **kwargs)


replace_attr(
    MLASelfAttention,
    "get_query_key_value_tensors",
    _get_query_key_value_tensors,
    reason="Keep normalized KV latents and the shared RoPE key separate for SGLang's absorbed MLA layout.",
    upstream_path="megatron.core.transformer.multi_latent_attention.MLASelfAttention.get_query_key_value_tensors",
    current_path="musa_titan/megatron/core/transformer/multi_latent_attention.py",
    authored={
        "author": "dinglei",
        "modified_date": "2026-12-13",
        "upstream": {"megatron": {
            "branch": "core_v0.19.0",
            "commit": "5be9626709af2722333bf54797c954c09edeada3",
            "commit_date": "2026-08-19T18:51:14+00:00",
        }},
    },
    commit_branch_verified=True,
)
replace_attr(
    MultiLatentAttention,
    "_run_core_attention",
    _run_core_attention,
    reason="Match SGLang's paged MQA forward pass and reconstruct per-head K and V for MHA backward.",
    upstream_path="megatron.core.transformer.multi_latent_attention.MultiLatentAttention._run_core_attention",
    current_path="musa_titan/megatron/core/transformer/multi_latent_attention.py",
    authored={
        "author": "dinglei",
        "modified_date": "2026-12-13",
        "upstream": {"megatron": {
            "branch": "core_v0.19.0",
            "commit": "5be9626709af2722333bf54797c954c09edeada3",
            "commit_date": "2026-08-19T18:51:14+00:00",
        }},
    },
    commit_branch_verified=True,
)
