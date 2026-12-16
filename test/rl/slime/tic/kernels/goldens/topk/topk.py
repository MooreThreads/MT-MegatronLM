"""Independent CPU FP64 reference for Top-7 and renormalized Top-8."""

import torch


def topk(logits: torch.Tensor, k: int = 8, *, save_full_probs: bool = False):
    """Rank full-softmax scores with smaller expert IDs first on ties."""
    if logits.device.type != "cpu" or logits.dtype != torch.bfloat16:
        raise ValueError("golden logits must be CPU BF16")
    if logits.ndim != 2 or (k, logits.shape[1]) not in ((7, 80), (8, 128)):
        raise ValueError("expected [T, 80] for Top-7 or [T, 128] for Top-8")
    if not torch.isfinite(logits).all():
        raise ValueError("golden logits must be finite")
    if save_full_probs and k != 7:
        raise ValueError("save_full_probs is only supported for Top-7")

    probs = torch.softmax(logits.double(), dim=-1)
    indices = probs.argsort(dim=-1, descending=True, stable=True)[:, :k]
    weights = probs.gather(1, indices)
    if k == 8:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    if save_full_probs:
        return weights, indices, probs
    return weights, indices
