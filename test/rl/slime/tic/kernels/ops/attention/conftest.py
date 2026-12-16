"""MUSA BF16 MATE attention fixtures; CPU FP64 reference and strict byte checks."""

import importlib.metadata

import pytest
import torch
import torch_musa  # noqa: F401

from kernels.aligned.attention.attention import attention_varlen, attention_with_kvcache

SCALE = 128**-0.5


def pytest_report_header(config):
    lines = [
        f"torch={torch.__version__}, torch_musa={torch_musa.__version__}, "
        f"mate={importlib.metadata.version('mate')}",
        "BF16 causal D128 forward via MATE (MATE_ENABLE_BATCH_INVARIANT=1); CPU FP64 reference",
    ]
    if torch.musa.is_available():
        lines.append(f"device={torch.musa.get_device_name(torch.musa.current_device())}")
    return lines


class AttentionChecks:
    def __init__(self):
        self.device = torch.device("musa", torch.musa.current_device())

    def random(self, lengths, heads=(32, 4), seed=731):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return tuple(
            torch.randn(sum(lengths), h, 128, generator=gen).bfloat16()
            for h in (heads[0], heads[1], heads[1])
        )

    def prefix(self, lengths):
        return torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()],
            dtype=torch.int32,
            device=self.device,
        )

    def varlen(self, q, k, v, qlengths, klengths=None, scale=SCALE):
        klengths = qlengths if klengths is None else klengths
        assert sum(qlengths) == q.shape[0] and sum(klengths) == k.shape[0]
        q_g, k_g, v_g = (t.to(self.device).contiguous() for t in (q, k, v))
        out, lse = attention_varlen(
            q_g,
            k_g,
            v_g,
            self.prefix(qlengths),
            self.prefix(klengths),
            max(qlengths),
            max(klengths),
            softmax_scale=scale,
            causal=True,
            return_softmax_lse=True,
            num_splits=1,
        )
        return out, lse

    def cache(self, q, caches, kw):
        out, lse = attention_with_kvcache(q, caches[0], caches[1], **kw)
        if q.ndim == 4:
            out = out.reshape(-1, *out.shape[2:])
            lse = lse.permute(1, 0, 2).reshape(q.shape[2], -1)
        return out, lse

    def paged(self, k, v, lengths, page_size, initial=None, seed=731):
        initial = lengths if initial is None else initial
        need = [(n + page_size - 1) // page_size for n in lengths]
        total = sum(need) + 3
        perm = torch.randperm(total, generator=torch.Generator().manual_seed(seed)).tolist()
        width = max(need)
        k_cache = torch.zeros((total, page_size, k.shape[1], 128), dtype=torch.bfloat16)
        v_cache = torch.zeros_like(k_cache)
        expected_k, expected_v = k_cache.clone(), v_cache.clone()
        table = torch.zeros((len(lengths), width), dtype=torch.int32)
        cursor, offset = 0, 0
        for row, (full, pre, n_pages) in enumerate(zip(lengths, initial, need)):
            pages = perm[cursor : cursor + n_pages]
            cursor += n_pages
            table[row, :n_pages] = torch.tensor(pages, dtype=torch.int32)
            for idx, page in enumerate(pages):
                start = idx * page_size
                end_full = min(full, start + page_size)
                end_pre = min(pre, start + page_size)
                if end_pre > start:
                    k_cache[page, : end_pre - start] = k[offset + start : offset + end_pre]
                    v_cache[page, : end_pre - start] = v[offset + start : offset + end_pre]
                if end_full > start:
                    expected_k[page, : end_full - start] = k[offset + start : offset + end_full]
                    expected_v[page, : end_full - start] = v[offset + start : offset + end_full]
            offset += full
        caches = (k_cache.to(self.device), v_cache.to(self.device))
        expected = (expected_k, expected_v)
        kw = dict(
            cache_seqlens=torch.tensor(initial, dtype=torch.int32, device=self.device),
            page_table=table.to(self.device),
            causal=True,
            return_softmax_lse=True,
            num_splits=1,
        )
        return caches, kw, expected

    def reference(self, q, k, v, qlengths, klengths=None, scale=SCALE):
        """CPU FP64 causal GQA reference returning (output_fp64, lse_fp64)."""
        klengths = qlengths if klengths is None else klengths
        outs, lses = [], []
        q_off, k_off = 0, 0
        repeat = q.shape[1] // k.shape[1]
        for ql, kl in zip(qlengths, klengths):
            qi = q[q_off : q_off + ql].cpu().double().transpose(0, 1)  # [Hq, ql, D]
            ki = k[k_off : k_off + kl].cpu().double().repeat_interleave(repeat, dim=1).transpose(0, 1)
            vi = v[k_off : k_off + kl].cpu().double().repeat_interleave(repeat, dim=1).transpose(0, 1)
            scores = torch.matmul(qi, ki.transpose(-1, -2)) * scale  # [Hq, ql, kl]
            q_pos = torch.arange(kl - ql, kl).unsqueeze(1)
            k_pos = torch.arange(kl).unsqueeze(0)
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
            lse = torch.logsumexp(scores, dim=-1)  # [Hq, ql]
            probs = torch.exp(scores - lse.unsqueeze(-1))
            out = torch.matmul(probs, vi).transpose(0, 1)  # [ql, Hq, D]
            outs.append(out)
            lses.append(lse)
            q_off += ql
            k_off += kl
        return torch.cat(outs, dim=0), torch.cat(lses, dim=1)

    def bits(self, actual, expected, label=""):
        a = actual.detach().cpu().contiguous()
        b = expected.detach().cpu().contiguous()
        assert a.shape == b.shape and a.dtype == b.dtype, label
        a_u8 = a.reshape(-1).view(torch.uint8)
        b_u8 = b.reshape(-1).view(torch.uint8)
        bad = (a_u8 != b_u8).nonzero().flatten()
        if bad.numel():
            pytest.fail(f"{label}: {bad.numel()} byte mismatches (first={bad[0].item()})")

    def same(self, actual, expected, label=""):
        self.bits(actual[0], expected[0], f"{label} [out]")
        self.bits(actual[1], expected[1], f"{label} [lse]")

    def close(self, actual, reference, label="", record_property=None, case=None, impl="aligned"):
        out_a, lse_a = actual[0].detach().cpu().double(), actual[1].detach().cpu().double()
        out_r, lse_r = reference[0].double(), reference[1].double()
        assert torch.isfinite(out_a).all() and torch.isfinite(lse_a).all(), label
        out_diff = (out_a - out_r).abs()
        lse_diff = (lse_a - lse_r).abs()
        if record_property is not None and case is not None:
            record_property("attention_error", {
                "case": case,
                "output": "out",
                "implementation": impl,
                "mean_abs_diff": out_diff.mean().item(),
                "max_abs_diff": out_diff.max().item(),
            })
            record_property("attention_error", {
                "case": case,
                "output": "lse",
                "implementation": impl,
                "mean_abs_diff": lse_diff.mean().item(),
                "max_abs_diff": lse_diff.max().item(),
            })
        assert out_diff.max().item() < 2e-2, f"{label}: out max_abs_diff={out_diff.max().item()}"
        assert lse_diff.max().item() < 2e-3, f"{label}: lse max_abs_diff={lse_diff.max().item()}"


@pytest.fixture(scope="session")
def attention():
    if not torch.musa.is_available():
        pytest.fail("Attention tests require MUSA")
    return AttentionChecks()
