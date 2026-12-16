"""Check registration separately from per-call switches."""

import os
import subprocess
import sys

import pytest


def test_patch_registration_is_idempotent():
    import musa_titan
    from megatron.core.models.common.embeddings import rope_utils
    from megatron.core.transformer.moe import moe_layer, router, token_dispatcher

    def hooks():
        return (
            router.topk_routing_with_score_function,
            rope_utils.apply_rotary_pos_emb,
            moe_layer.MoELayer.postprocess,
            token_dispatcher.MoEAlltoAllTokenDispatcher.combine_postprocess,
        )

    first = hooks()
    musa_titan.apply_rl_patch()
    assert hooks() == first


def test_rope_aliases_share_patched_function():
    from megatron.core.models.common.embeddings import rope_utils
    from megatron.core.transformer import attention, multi_latent_attention

    apply_rotary_pos_emb = sys.modules[
        "musa_titan.megatron.core.models.common.embeddings.rope_utils"
    ].apply_rotary_pos_emb

    assert rope_utils.apply_rotary_pos_emb is apply_rotary_pos_emb
    assert attention.apply_rotary_pos_emb is apply_rotary_pos_emb
    assert multi_latent_attention.apply_rotary_pos_emb is apply_rotary_pos_emb


@pytest.mark.parametrize("flag", [None, "0", "1"], ids=["unset", "disabled", "enabled"])
def test_moe_registration_follows_startup_flag(flag):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    if flag is None:
        env.pop("USE_RL_ALIGNED_MOE")
    else:
        env["USE_RL_ALIGNED_MOE"] = flag
    subprocess.run([sys.executable, __file__], env=env, check=True, timeout=100)


if __name__ == "__main__":
    import musa_titan

    musa_titan.apply_rl_patch()
    moe_layer = sys.modules["musa_titan.megatron.core.transformer.moe.moe_layer"]
    token_dispatcher = sys.modules["musa_titan.megatron.core.transformer.moe.token_dispatcher"]
    enabled = os.getenv("USE_RL_ALIGNED_MOE") == "1"
    for owner, wrapper in (
        (moe_layer.module.MoELayer, moe_layer.postprocess),
        (token_dispatcher.module.MoEAlltoAllTokenDispatcher, token_dispatcher.combine_postprocess),
    ):
        expected = wrapper if enabled else wrapper.__wrapped__
        assert getattr(owner, wrapper.__name__) is expected, wrapper.__name__
