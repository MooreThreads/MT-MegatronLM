"""SGLang's installed unquantized Linear method, including MUSA dispatch."""

import torch
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod


_method = UnquantizedLinearMethod()


def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    layer = torch.nn.Module()
    layer.weight = b.t()
    return _method.apply(layer, a, bias=None)
