"""Function-level patch for aligned MoE postprocessing."""

import os
from functools import wraps

import torch

from musa_titan.utils.patching import replace_attr

from megatron.core.transformer.moe import moe_layer as module


@wraps(module.MoELayer.postprocess)
def postprocess(*args, **kwargs):
    if os.getenv("USE_RL_ALIGNED_MOE") == "1":
        self, output, shared_expert_output = args[:3]

        # HACK(@dinglei): for rl align
        # Pass None to defer Megatron's shared expert addition. Match SGLang's
        # rounding order by scaling the combined routed output with alpha during
        # the add, leaving the shared expert output unscaled.
        routed = postprocess.__wrapped__(self, output, None, *args[3:], **kwargs)
        if shared_expert_output is None:
            return routed
        return torch.add(shared_expert_output, routed, alpha=self.config.moe_router_topk_scaling_factor)
        # HACK END
    else:  # upstream implementation
        return postprocess.__wrapped__(*args, **kwargs)


if os.getenv("USE_RL_ALIGNED_MOE") == "1":
    replace_attr(
        module.MoELayer,
        "postprocess",
        postprocess,
        reason="Match SGLang by scaling the combined routed output when adding it to the shared expert output.",
        upstream_path="megatron.core.transformer.moe.moe_layer.MoELayer.postprocess",
        current_path="musa_titan/megatron/core/transformer/moe/moe_layer.py",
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
