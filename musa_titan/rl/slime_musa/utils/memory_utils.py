"""Function-level patch for releasing the MUSA host allocator cache."""

from functools import wraps

from musa_titan.utils.patching import replace_attr

from slime.utils import memory_utils as module

original = module.clear_memory

@wraps(original)
def clear_memory(clear_host_memory=False):
    original(clear_host_memory=False)
    if clear_host_memory:
        import torch_musa
        torch_musa._MUSAC._host_emptyCache()

replace_attr(
    module, "clear_memory", clear_memory,
    reason="Release the MUSA pinned host allocator cache when the Slime trainer sleeps",
    upstream_path="slime.utils.memory_utils.clear_memory",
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
    current_path="musa_titan/rl/slime_musa/utils/memory_utils.py",
    commit_branch_verified=True,
)
