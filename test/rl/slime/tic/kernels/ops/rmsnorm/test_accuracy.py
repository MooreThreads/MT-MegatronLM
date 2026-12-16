"""RMSNORM accuracy, golden self-checks and interface contracts."""

import pytest
import torch

from kernels.ops.accuracy import assert_aligned_accuracy

# qwen3-30B-A3B-2507.sh: --hidden-size 2048 --norm-epsilon 1e-6.
HIDDEN_SIZE = 2048
EPS = 1e-6


@pytest.mark.parametrize("rows", [9, 33, 257, 1023])
def test_accuracy_regular(accuracy_case, record_property, rows):
    # Fixed-seed random non-unit weights for every implementation.
    inputs = accuracy_case.make((rows, HIDDEN_SIZE), seed=0)
    errors = accuracy_case.compare(inputs, record_property, EPS)
    for label, metrics in errors.items():
        assert_aligned_accuracy(f"{accuracy_case.name} shape={tuple(inputs[0].shape)}", label, metrics)


def test_contract_outputs(case):
    case.check(case.make(seed=9))


@pytest.mark.parametrize("case", ["rmsnorm"], indirect=True)
def test_contract_rmsnorm_aux_preserves_normalized(case):
    x, residual, weight = case.make(seed=9)
    default_output = case.op(x, weight, 1e-6)
    assert isinstance(default_output, torch.Tensor)
    with_aux = case.run((x, residual, weight))
    case.equal((with_aux[0],), (default_output,), "return_aux preserves normalized")


@pytest.mark.parametrize("case", ["fused"], indirect=True)
def test_contract_residual_rounded_to_input_dtype(case):
    # Residual sum is rounded to input dtype before RMSNorm (matching plain add + rms_norm).
    x, residual, weight = case.make(seed=8)
    x.fill_(1.0)
    residual[:, ::2] = 3.0 / 1024.0
    residual[:, 1::2] = 5.0 / 1024.0
    weight.fill_(1.0)
    actual, saved, _ = case.check((x, residual, weight))
    expected_sum = x + residual
    case.equal((saved,), (expected_sum,), "residual sum matches input dtype addition")
    if case.dtype == torch.bfloat16:
        rounded = expected_sum.detach().cpu().float()
        expected = (rounded / torch.sqrt((rounded * rounded).mean(-1, keepdim=True) + 1e-6)).to(case.dtype)
        case.equal((actual.cpu(),), (expected,), "BF16 rounded residual normalization")


@pytest.mark.parametrize("invalid", ["residual_shape", "residual_dtype", "weight_dtype", "empty_hidden"])
@pytest.mark.parametrize("case", ["fused"], indirect=True)
def test_contract_invalid_inputs(case, invalid):
    x, residual, weight = case.make(seed=9)
    other_dtype = torch.bfloat16 if case.dtype == torch.float32 else torch.float32
    if invalid == "residual_shape":
        residual = residual[:1]
    elif invalid == "residual_dtype":
        residual = residual.to(other_dtype)
    elif invalid == "weight_dtype":
        weight = weight.to(other_dtype)
    else:
        x, residual, weight = x[:, :0], residual[:, :0], weight[:0]
    with pytest.raises(ValueError):
        case.run((x, residual, weight))


@pytest.mark.parametrize("eps", [0.0, -1e-6, float("nan"), float("inf")])
@pytest.mark.parametrize("case", ["fused"], indirect=True)
def test_contract_invalid_epsilon(case, eps):
    with pytest.raises(ValueError, match="eps must be finite and positive"):
        case.run(case.make(seed=9), eps)


@pytest.mark.parametrize("index", [0, 1, 2], ids=["input", "residual", "weight"])
@pytest.mark.parametrize("case", ["fused"], indirect=True)
def test_contract_autograd_rejected(case, index):
    inputs = case.make(seed=9)
    inputs[index].requires_grad_(True)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="does not implement autograd"):
        case.run(inputs)


@pytest.mark.parametrize("bad_shape", [(128,), (1, 2048)])
def test_contract_bad_weight(case, bad_shape):
    x, residual, _ = case.make(seed=9)
    weight = torch.ones(bad_shape, dtype=case.dtype, device=case.device)
    error = AssertionError if case.name == "rmsnorm" else ValueError
    with pytest.raises(error):
        case.run((x, residual, weight))
