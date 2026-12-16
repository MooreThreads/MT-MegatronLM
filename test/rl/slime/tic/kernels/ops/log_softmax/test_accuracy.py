import pytest
import torch
import torch_musa
from sglang.srt.batch_invariant_ops import log_softmax as sglang_log_softmax

from kernels.ops.accuracy import assert_aligned_accuracy
from kernels.aligned.log_softmax.log_softmax import log_softmax
from kernels.goldens.log_softmax.log_softmax import log_softmax as golden_log_softmax


@pytest.mark.parametrize("shape", [(1, 129280), (8, 129280), (3, 1025)])
def test_accuracy(shape, record_property):
    logits = torch.randn(shape, generator=torch.Generator().manual_seed(21))
    reference = golden_log_softmax(logits, dim=-1)
    device_logits = logits.to("musa")
    aligned = log_softmax(device_logits).cpu()
    original = sglang_log_softmax(device_logits).cpu()
    errors = {}
    for impl, output in (("aligned", aligned), ("sglang", original)):
        assert output.shape == logits.shape and output.dtype == torch.float32
        diff = (output.double() - reference).abs()
        mean_diff, max_diff = diff.mean().item(), diff.max().item()
        errors[impl] = (mean_diff, max_diff)
        record_property("log_softmax_error", {
            "case": str(shape),
            "output": "log_probs",
            "implementation": impl,
            "mean_abs_diff": mean_diff,
            "max_abs_diff": max_diff,
        })
    assert_aligned_accuracy(f"log_softmax {shape}", "log_probs", errors)
    assert torch.equal(aligned.view(torch.uint8), original.view(torch.uint8))
