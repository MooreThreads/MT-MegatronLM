"""Disable Megatron's memory-saver regions while retaining preload hooks."""

from megatron.training import training
from megatron.core.inference.contexts import dynamic_context

for module in (training, dynamic_context):
    module.HAVE_TORCH_MEMORY_SAVER = False
    saver = getattr(module, "torch_memory_saver", None)
    if saver is not None:
        saver.hook_mode = "preload"
