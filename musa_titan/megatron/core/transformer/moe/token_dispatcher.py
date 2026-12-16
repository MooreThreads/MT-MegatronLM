"""Function-level patches for aligned AlltoAll permutation and combination."""

import os
from functools import wraps

import transformer_engine

from musa_titan.utils.patching import replace_attr

from megatron.core.transformer.moe import token_dispatcher as module
from transformer_engine.pytorch import permutation


@wraps(module.MoEAlltoAllTokenDispatcher.combine_postprocess)
def combine_postprocess(*args, **kwargs):
    if os.getenv("USE_RL_ALIGNED_MOE") == "1":
        self, permutated_local_input_tokens = args[:2]

        # HACK(@dinglei): for rl align
        # The experts use unit weights before FC2, so apply the routing weights here.
        # Pass the original TopK IDs so TE sums each token's weighted expert outputs
        # in the same order as SGLang (topk order), avoiding rounding differences from expert-ID order.
        output = permutation.moe_unpermute(
            permutated_local_input_tokens,
            self.reversed_local_input_permutation_mapping,
            merging_probs=self.probs,
            restore_shape=self.hidden_shape_before_permute,
            topk_ids=self.routing_map._topk_order_expert_ids,
        ).view(self.hidden_shape)
        self.probs = None
        self.routing_map = None
        return output
        # HACK END
    else:  # upstream implementation
        return combine_postprocess.__wrapped__(*args, **kwargs)


if os.getenv("USE_RL_ALIGNED_MOE") == "1":
    replace_attr(
        module.MoEAlltoAllTokenDispatcher,
        "combine_postprocess",
        combine_postprocess,
        reason="Pass the original TopK IDs and routing weights to TE unpermute to match SGLang's reduction order.",
        upstream_path="megatron.core.transformer.moe.token_dispatcher.MoEAlltoAllTokenDispatcher.combine_postprocess",
        current_path="musa_titan/megatron/core/transformer/moe/token_dispatcher.py",
        commits={"transformer_engine": transformer_engine.__version__},
        authored={
            "author": "dinglei",
            "modified_date": "2026-12-13",
            "upstream": {
                "megatron": {
                    "branch": "core_v0.19.0",
                    "commit": "5be9626709af2722333bf54797c954c09edeada3",
                    "commit_date": "2026-08-19T18:51:14+00:00",
                },
                "transformer_engine": {
                    "branch": "main",
                    "commit": "3a6719c2fa23c8777e7fe39da5bd32fa1875259a",
                    "commit_date": "2026-12-14T14:48:46+08:00",
                },
            },
        },
        commit_branch_verified=True,
    )
