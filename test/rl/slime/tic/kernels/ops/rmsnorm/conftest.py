"""MUSA-only fixtures and shared numerical checks for RMSNorm."""

import hashlib
import importlib
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401 -- registers the MUSA backend
import triton

ROOT = Path(__file__).resolve().parents[3]
MODULES = {
    "rmsnorm": "kernels.aligned.rmsnorm.rmsnorm",
    "fused": "kernels.aligned.rmsnorm.fused_add_rmsnorm",
}
GOLDENS = {
    "rmsnorm": ("kernels.goldens.rmsnorm.rmsnorm", "rmsnorm"),
    "fused": ("kernels.goldens.rmsnorm.add_rmsnorm", "add_rmsnorm"),
}


def pytest_report_header(config):
    lines = [f"torch={torch.__version__}, torch_musa={torch_musa.__version__}, "
             f"triton={triton.__version__}"]
    if torch.musa.is_available():
        lines.append(f"device=musa:{torch.musa.current_device()} "
                     f"{torch.musa.get_device_name(torch.musa.current_device())}")
    modules = list(MODULES.values()) + [entry[0] for entry in GOLDENS.values()]
    for implementation in ("megatron", "sglang"):
        modules.extend(f"kernels.{implementation}.rmsnorm.{name}"
                       for name in ("rmsnorm", "fused_add_rmsnorm"))
    for module in modules:
        path = Path(importlib.import_module(module).__file__).resolve()
        lines.append(f"source={path} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    return lines


@pytest.fixture(scope="session", autouse=True)
def musa():
    if not torch.musa.is_available():
        pytest.fail("MUSA is required; CPU fallback and skipped acceptance are not supported")
    return torch.device("musa", torch.musa.current_device())


@pytest.fixture(params=[torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def dtype(request):
    return request.param


def _assert_bytes(actual, expected, context):
    assert actual.shape == expected.shape, context
    assert actual.dtype == expected.dtype, context
    a = actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    b = expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    bad = (a != b).nonzero().flatten()
    if bad.numel():
        first = bad[0].item()
        pytest.fail(f"{context}: byte_mismatches={bad.numel()}, first_byte={first}, "
                    f"actual={a[first].item()}, expected={b[first].item()}")


def _assert_close(actual, expected, tolerance, context):
    a, b = actual.detach().cpu().float(), expected.detach().cpu().float()
    assert a.shape == b.shape, context
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), context
    diff = (a - b).abs()
    bad = diff > tolerance + tolerance * b.abs()
    indices = bad.nonzero()
    first = tuple(indices[0].tolist()) if indices.shape[0] else None
    detail = (f"{context}: max_abs_diff={diff.max().item():.9g}, "
              f"out_of_tolerance={bad.sum().item()}, first_index={first}")
    torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance, msg=detail)


class OperatorCase:
    """Keep the same data, reference and checks for both forward interfaces."""

    def __init__(self, name, dtype, device, implementation="aligned"):
        self.name, self.dtype, self.device = name, dtype, device
        self.implementation = implementation
        function = "rmsnorm" if name == "rmsnorm" else "fused_add_rmsnorm"
        module_name = (MODULES[name] if implementation == "aligned"
                       else f"kernels.{implementation}.rmsnorm.{function}")
        module = importlib.import_module(module_name)
        if implementation == "aligned":
            function = ("rms_norm" if name == "rmsnorm"
                        else "fused_add_rmsnorm")
        self.op = getattr(module, function)
        self.seed = None

    def make(self, shape=(7, 2048), seed=0):
        self.seed = seed
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return tuple(torch.randn(size, generator=gen).to(self.dtype).to(self.device)
                     for size in (shape, shape, (shape[-1],)))

    def context(self, inputs, eps):
        return (f"implementation={self.implementation}, op={self.name}, "
                f"shape={tuple(inputs[0].shape)}, dtype={self.dtype}, "
                f"eps={eps}, seed={self.seed}")

    def run(self, inputs, eps=1e-6):
        x, residual, weight = inputs
        if self.name == "rmsnorm":
            if self.implementation == "aligned":
                return self.op(x, weight, eps, return_aux=True)
            return (self.op(x, weight, eps),)
        return self.op(x, residual, weight, eps)

    def run_with_saved_rstd(self, inputs, eps):
        """Capture the actual saved rstd without replacing torch.rms_norm."""
        saved_rstd = []
        row_shape = inputs[0].shape[:-1]

        def pack(tensor):
            # In this BF16 path, input/weight are BF16; the row-wise rstd is FP32.
            if tensor.dtype == torch.float32 and tensor.shape == row_shape:
                saved_rstd.append(tensor.detach())
            return tensor.detach()

        with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            training_inputs = tuple(t.detach().clone().requires_grad_(True) for t in inputs)
            outputs = self.run(training_inputs, eps)
        assert len(saved_rstd) == 1, (
            f"{self.context(inputs, eps)}: expected one saved FP32 rstd with "
            f"shape={tuple(row_shape)}, found {len(saved_rstd)}; no recomputation fallback"
        )
        return tuple(t.detach() for t in outputs) + (saved_rstd[0],)

    def compare(self, inputs, record_property, eps=1e-6):
        """Report absolute errors against the repository's CPU FP64 golden."""
        module_name, function = GOLDENS[self.name]
        module = importlib.import_module(module_name)
        x, residual, weight = (t.detach().cpu() for t in inputs)
        golden = getattr(module, function)
        if self.name == "rmsnorm":
            reference = golden(x, weight, eps, return_aux=True)
            labels = ("normalized", "rstd")
        else:
            reference = golden(x, residual, weight, eps, return_aux=True)[:3]
            labels = ("normalized", "residual_sum", "rstd")
        errors = {label: {} for label in labels}
        for name in ("megatron", "sglang", "aligned"):
            case = self if name == "aligned" else OperatorCase(self.name, self.dtype, self.device, name)
            case.seed = self.seed
            case.case_id = self.case_id
            output_labels = labels if name == "aligned" else labels[:-1]
            case._compare_outputs(inputs, eps, output_labels, reference, errors, record_property)
        return errors

    def _compare_outputs(self, inputs, eps, labels, reference, errors, record_property):
        # SGLang mutates input and residual; every call receives independent storage.
        outputs = self.run(tuple(t.clone() for t in inputs), eps)
        assert len(outputs) == len(labels), self.context(inputs, eps)
        for label, actual, expected in zip(labels, outputs, reference):
            dtype = torch.float32 if label == "rstd" else self.dtype
            assert actual.device == self.device, self.context(inputs, eps)
            assert actual.dtype == dtype, self.context(inputs, eps)
            assert actual.shape == expected.shape, self.context(inputs, eps)
            assert expected.device.type == "cpu" and expected.dtype == torch.float64, (
                self.context(inputs, eps) + f", {label}: golden must return CPU FP64"
            )
            a, b = actual.detach().cpu().double(), expected
            assert torch.isfinite(a).all() and torch.isfinite(b).all(), self.context(inputs, eps)
            diff = (a - b).abs()
            mean_diff, max_diff = diff.mean().item(), diff.max().item()
            errors[label][self.implementation] = (mean_diff, max_diff)
            record_property("rmsnorm_error", {
                "case": self.case_id,
                "implementation": self.implementation,
                "operator": self.name,
                "output": label,
                "input_shape": tuple(inputs[0].shape),
                "shape": "x".join(str(size) for size in actual.shape),
                "dtype": str(actual.dtype),
                "eps": eps,
                "seed": self.seed,
                "elements": diff.numel(),
                "mean_abs_diff": mean_diff,
                "max_abs_diff": max_diff,
            })

    def reference(self, inputs, eps=1e-6):
        x, residual, weight = (t.detach().cpu().float() for t in inputs)
        s = x if self.name == "rmsnorm" else (x + residual).to(self.dtype).float()
        rstd = 1.0 / torch.sqrt((s * s).mean(dim=-1) + eps)
        y = s * rstd.unsqueeze(-1) * weight
        independent = F.rms_norm(s, (s.shape[-1],), weight, eps)
        _assert_close(y, independent, 2e-5, "CPU formula vs F.rms_norm")
        if self.name == "rmsnorm":
            return y, rstd
        return y, s.to(self.dtype), rstd

    def equal(self, actual, expected, label="invariance"):
        assert len(actual) == len(expected)
        for index, (a, b) in enumerate(zip(actual, expected)):
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            _assert_bytes(a, b, f"op={self.name}, dtype={self.dtype}, seed={self.seed}, "
                          f"{label}, output={index}, shape={tuple(a.shape)}")

    def check(self, inputs, eps=1e-6):
        context = self.context(inputs, eps)
        before = tuple(t.clone() for t in inputs)
        reference = self.reference(inputs, eps)
        outputs = self.run(inputs, eps)
        assert len(outputs) == (2 if self.name == "rmsnorm" else 3), context
        expected_dtypes = ((self.dtype, torch.float32) if self.name == "rmsnorm"
                           else (self.dtype, self.dtype, torch.float32))
        for index, out in enumerate(outputs):
            assert out.device == self.device, context
            assert out.dtype == expected_dtypes[index], context
            assert out.shape == reference[index].shape, context
            assert torch.isfinite(out).all(), context
        tolerance = 2e-5 if self.dtype == torch.float32 else 2e-2
        _assert_close(outputs[0], reference[0], tolerance, context + ", normalized")
        if self.name == "fused":
            _assert_bytes(outputs[1], reference[1], context + ", residual_sum")
            _assert_close(outputs[2], reference[2], 2e-5, context + ", rstd")
        else:
            _assert_close(outputs[1], reference[1], 2e-5, context + ", rstd")
        for index, (a, b) in enumerate(zip(inputs, before)):
            _assert_bytes(a, b, context + f", input_unchanged={index}")
        pointers = [t.untyped_storage().data_ptr() for t in (*inputs, *outputs)]
        assert len(set(pointers)) == len(pointers), context + ", independent storage"
        return outputs


@pytest.fixture(params=["rmsnorm", "fused"])
def case(request, dtype, musa):
    return OperatorCase(request.param, dtype, musa)


@pytest.fixture(params=["rmsnorm", "fused"])
def accuracy_case(request, musa):
    case = OperatorCase(request.param, torch.bfloat16, musa)
    params = ", ".join(
        f"{key}={value!r}" for key, value in sorted(request.node.callspec.params.items())
        if key != "accuracy_case"
    )
    case.case_id = f"{request.node.originalname}[{params}]"
    return case
