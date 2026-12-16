# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""SGLang 84dd1f17f MUSA forward calls backed by the installed JIT kernels.

Packed: srt/layers/activation.py, SiluAndMul.forward_musa -> _musa_act_and_mul.
Masked: srt/hardware_backend/musa/jit_kernel/csrc/activation.py, act_and_mul_masked.
"""

from sglang.srt.hardware_backend.musa.jit_kernel import act_and_mul, act_and_mul_masked


def swiglu(x):
    width = x.shape[-1]
    return act_and_mul(x.view(-1, width), activation="silu").view(*x.shape[:-1], width // 2)


def silu_and_mul_masked_fwd(x, output, masked_m):
    act_and_mul_masked(x, output, masked_m, activation="silu")
    return output
