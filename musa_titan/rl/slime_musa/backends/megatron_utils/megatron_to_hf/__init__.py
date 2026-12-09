"""Function-level patch for DeepSeek V2 conversion."""

from functools import wraps

from musa_titan.utils.patching import replace_attr

from slime.backends.megatron_utils import megatron_to_hf as module

original = module._convert_to_hf_core

@wraps(original)
def _convert_to_hf_core(args, model_name, name, param):
    if "deepseekv2" in model_name.lower().replace("_", "").replace("-", ""):
        model_name = "deepseekv3"
    return original(args, model_name, name, param)

replace_attr(
    module, "_convert_to_hf_core", _convert_to_hf_core,
    reason="Use the existing MLA and MoE weight conversion for DeepSeek V2 models",
    upstream_path="slime.backends.megatron_utils.megatron_to_hf._convert_to_hf_core",
    commits={"slime": "79aa41a884ab0bf65222c94418f6357d3c31192b"},
    authored={
        "author": "junting",
        "modified_date": "2026-11-27",
        "upstream": {
            "slime": {
                "branch": "main",
                "commit": "79aa41a884ab0bf65222c94418f6357d3c31192b",
                "commit_date": "2026-11-06T07:32:32+08:00",
            },
        },
    },
    current_path="musa_titan/rl/slime_musa/backends/megatron_utils/megatron_to_hf/__init__.py",
    commit_branch_verified=True,
)
