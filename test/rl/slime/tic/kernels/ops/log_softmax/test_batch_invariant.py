import torch
import torch_musa

from kernels.aligned.log_softmax.log_softmax import log_softmax


def test_batch_invariant():
    logits = torch.randn((9, 129280), generator=torch.Generator().manual_seed(21)).to('musa')
    rows = logits[:5]
    order = [3, 1, 4, 0, 2]
    expected = log_softmax(rows).cpu().view(torch.uint8)
    for result in (log_softmax(logits)[:5], log_softmax(rows[order])[[3, 1, 4, 0, 2]],
                   torch.cat([log_softmax(part) for part in rows.split(2)]),
                   torch.cat([log_softmax(row[None]) for row in rows])):
        assert torch.equal(expected, result.cpu().view(torch.uint8))


def test_streaming_batch_mixed_ranges():
    from sglang.srt.batch_invariant_ops import log_softmax as reference

    logits = torch.randn((512, 129280), generator=torch.Generator().manual_seed(92)).to('musa')
    # Mix rows on either side of the native exponent range check in one launch.
    logits[::7, 3::1024] = -100.0
    logits[1::7, 1024:] = -torch.inf
    logits[2, 0] = torch.inf
    logits[3, 0] = torch.nan
    logits[4].fill_(-torch.inf)
    aligned = log_softmax(logits).view(torch.uint8)
    assert torch.equal(aligned, reference(logits).view(torch.uint8))
    for idx in (0, 1, 2, 3, 4, 255, 511):
        assert torch.equal(aligned[idx], log_softmax(logits[idx]).view(torch.uint8))
