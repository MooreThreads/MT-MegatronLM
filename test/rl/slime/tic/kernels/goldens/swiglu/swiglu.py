"""Independent FP64 SwiGLU reference evaluated on the actual input values."""

import torch


def swiglu(x, weights=None):
    if x.shape[-1] % 2:
        raise ValueError("gate and up must have the same width")
    gate, up = x.double().chunk(2, dim=-1)
    output = (gate * torch.sigmoid(gate)) * up
    if weights is not None:
        if weights.shape != (*x.shape[:-1], 1):
            raise ValueError("expected one routing weight per row")
        output = output * weights.double()
    return output
