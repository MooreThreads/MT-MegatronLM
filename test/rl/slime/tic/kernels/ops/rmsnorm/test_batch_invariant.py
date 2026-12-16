"""RMSNORM repeat, batch and layout invariance checks."""

import pytest
import torch


def test_invariance_repeat(case):
    inputs = case.make((64, 2048), seed=2)
    expected = case.run(inputs)
    for repeat in range(1, 10):
        case.equal(case.run(inputs), expected, f"repeat={repeat}")


@pytest.mark.parametrize("hidden", [128, 2048])
@pytest.mark.parametrize("rows", [1, 7, 64, 257])
def test_invariance_batch_position_neighbors(case, rows, hidden):
    target_x, target_r, weight = case.make((1, hidden), seed=3)
    expected = case.run((target_x, target_r, weight))
    for pos in sorted({0, rows // 2, rows - 1}):
        for neighbor_seed in (30, 31):
            x, residual, _ = case.make((rows, hidden), seed=neighbor_seed)
            x[pos:pos + 1], residual[pos:pos + 1] = target_x, target_r
            outputs = case.run((x, residual, weight))
            case.equal(tuple(t[pos:pos + 1] for t in outputs), expected,
                       f"rows={rows}, position={pos}, neighbors={neighbor_seed}")


@pytest.mark.parametrize("hidden", [128, 2048])
def test_invariance_padding_permutation_and_chunks(case, hidden):
    x, residual, weight = case.make((7, hidden), seed=3)
    expected = case.run((x, residual, weight))
    padded_x, padded_r, _ = case.make((19, hidden), seed=33)
    positions = torch.tensor([1, 3, 6, 8, 11, 14, 18], device=case.device)
    padded_x[positions], padded_r[positions] = x, residual
    padded = case.run((padded_x, padded_r, weight))
    case.equal(tuple(t[positions] for t in padded), expected, "padding")
    permutation = torch.tensor([6, 1, 4, 0, 5, 2, 3], device=case.device)
    inverse = torch.argsort(permutation)
    permuted = case.run((x[permutation], residual[permutation], weight))
    case.equal(tuple(t[inverse] for t in permuted), expected, "permutation")
    pieces = [case.run((x[a:b], residual[a:b], weight)) for a, b in [(0, 1), (1, 4), (4, 7)]]
    case.equal(tuple(torch.cat(parts, dim=0) for parts in zip(*pieces)), expected, "chunks")


def _strided_copy(tensor):
    storage = torch.empty((*tensor.shape[:-1], tensor.shape[-1] * 2),
                          device=tensor.device, dtype=tensor.dtype)
    view = storage[..., ::2]
    view.copy_(tensor)
    assert not view.is_contiguous()
    return view


def test_invariance_tensor_layout(case):
    x, residual, weight = case.make((6, 2048), seed=4)
    expected = case.run((x, residual, weight))
    shaped = case.run((x.reshape(2, 3, -1), residual.reshape(2, 3, -1), weight))
    case.equal(tuple(a.reshape(b.shape) for a, b in zip(shaped, expected)), expected, "3D")
    # Exercise noncontiguous inputs and weight separately as well as together.
    for selected in [(0,), (1,), (2,), (0, 1, 2)]:
        tensors = tuple(_strided_copy(t) if i in selected else t
                        for i, t in enumerate((x, residual, weight)))
        case.equal(case.run(tensors), expected, f"noncontiguous={selected}")
    single = case.run((x[:1], residual[:1], weight))
    vector = case.run((x[0], residual[0], weight))
    case.equal(tuple(a.reshape(b.shape) for a, b in zip(vector, single)), single, "1D")
