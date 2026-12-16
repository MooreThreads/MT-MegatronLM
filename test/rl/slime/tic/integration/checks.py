"""Exact comparisons for MUSA integration tests."""

import torch


def assert_bytes(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    actual_bytes = actual.detach().contiguous().reshape(-1).view(torch.uint8)
    expected_bytes = expected.detach().contiguous().reshape(-1).view(torch.uint8)
    torch.testing.assert_close(actual_bytes, expected_bytes, rtol=0, atol=0)
