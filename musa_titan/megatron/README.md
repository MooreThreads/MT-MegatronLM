# Megatron Patches

This directory contains MUSA adaptations and optimizations shared by Megatron
pretraining and reinforcement-learning training backends.

Code belongs here when it patches Megatron itself and can be reused across
training workflows.

`memory_saver.py` is installed by the shared Megatron patch entry point for
both pretraining and RL. It disables Megatron's memory-saver regions in the
training and dynamic-inference modules and sets the hook mode to `preload`.
Processes that use memory-saver allocations must preload its matching shared
library before Python starts; this behavior is independent of Slime colocate.
