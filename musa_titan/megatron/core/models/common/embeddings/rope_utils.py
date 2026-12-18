"""Function-level patch for aligned packed RoPE."""

import os
from functools import lru_cache, wraps

import torch

from musa_titan.utils.patching import replace_attr

from megatron.core.models.common.embeddings import rope_utils as module
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.transformer import attention, multi_latent_attention

try:
    from rl_engine.backends.musa.rope import neox
    from rl_engine.backends.musa.rope.interleaved import interleaved_rope

    have_rl_kernel_rope = True
except ImportError:
    have_rl_kernel_rope = False


@wraps(RotaryEmbedding.forward)
def forward(*args, **kwargs):
    if os.getenv("USE_RL_ALIGNED_ATTENTION") == "1":
        self, max_seq_len = args[:2]
        offset = kwargs.get("offset", 0)
        return _get_bf16_cos_sin_cache(self, max_seq_len, offset)
    else:  # upstream implementation
        return forward.__wrapped__(*args, **kwargs)


# HACK(@dinglei): for rl align
# Match SGLang's Qwen3 RoPE layout and precision by caching BF16 [cos | sin]
# for both Q and K. Build the cache outside inference mode so autograd can
# save it for backward even when inference populates the cache first.
@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _get_bf16_cos_sin_cache(self, max_seq_len, offset):
    return torch.cat(self.get_cos_sin(max_seq_len, offset), dim=-1).bfloat16()
# HACK END


@wraps(module.apply_rotary_pos_emb)
def apply_rotary_pos_emb(*args, **kwargs):
    if os.getenv("USE_RL_ALIGNED_ATTENTION") == "1":
        if not have_rl_kernel_rope:
            raise ImportError("Aligned RoPE requires RL-Kernel NeoX and interleaved RoPE.")

        t, freqs = args[:2]
        cu_seqlens = kwargs["cu_seqlens"]
        mla_rotary_interleaved = kwargs.get("mla_rotary_interleaved", False)

        # HACK(@dinglei): for rl align
        # Packed THD flattens multiple sequences. Subtract each sequence's start
        # so its first token indexes position 0 in the RoPE cache, as in SGLang.
        lengths = cu_seqlens.diff()
        starts = torch.repeat_interleave(cu_seqlens[:-1], lengths.long(), output_size=t.size(0))
        positions = torch.arange(t.size(0), device=t.device) - starts

        # Match SGLang's pairing of rotary dimensions. MLA rotates adjacent pairs,
        # while Qwen3 NeoX pairs each dimension with its counterpart in the other half.
        if mla_rotary_interleaved:
            return interleaved_rope(t, positions, freqs)
        return neox.neox_rope(positions, t, freqs)
        # HACK END
    else:  # upstream implementation
        return apply_rotary_pos_emb.__wrapped__(*args, **kwargs)


replace_attr(
    RotaryEmbedding, "forward", forward,
    reason="Match SGLang's BF16 [cos | sin] cache layout for Qwen3 NeoX RoPE.",
    upstream_path="megatron.core.models.common.embeddings.rotary_pos_embedding.RotaryEmbedding.forward",
    current_path="musa_titan/megatron/core/models/common/embeddings/rope_utils.py",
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
    module,
    "apply_rotary_pos_emb",
    apply_rotary_pos_emb,
    aliases=(multi_latent_attention, attention),
    reason="Match SGLang's RoPE using per-sequence positions from cu_seqlens and RL-Kernel's interleaved and NeoX kernels.",
    upstream_path="megatron.core.models.common.embeddings.rope_utils.apply_rotary_pos_emb",
    current_path="musa_titan/megatron/core/models/common/embeddings/rope_utils.py",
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
