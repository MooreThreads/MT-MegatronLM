import pytest
import torch

from kernels.aligned.rope.fused_qk_norm_rope import fused_qk_norm_rope


@pytest.mark.parametrize("mode", ["pure", "extend", "decode"])
def test_forward_rstd(dtype, musa, assert_bytes, mode):
    torch.manual_seed(42)
    t, hq, hk = 11, 19, 3
    eps = 3e-4
    opts = dict(device=musa, dtype=dtype)
    x = torch.randn((t, hq + 2 * hk, 128), **opts)
    qw, kw = torch.randn((2, 128), **opts)
    table = torch.randn((7, 128), **opts)
    pos = torch.arange(t, device=musa) % len(table)

    def run(ids, aux):
        kwargs = {}
        if mode != "pure":
            slots = torch.arange(len(ids), device=musa).flip(0)
            kc, vc = (torch.empty((len(ids), hk * 128), **opts) for _ in range(2))
            kwargs.update(slots=slots, k_cache=kc, v_cache=vc, return_k=mode != "decode")
        result = fused_qk_norm_rope(x[ids].flatten(1), qw, kw, pos[ids], table, hk,
                                    eps, return_aux=aux, **kwargs)
        if mode == "pure":
            return result, ()
        return result, (kc[slots], vc[slots])

    ids = torch.arange(t, device=musa)
    (q0, k0), cache0 = run(ids, False)
    (q, k, qr, kr), cache = run(ids, True)
    assert_bytes(q, q0)
    if mode == "decode":
        assert k is k0 is None
    else:
        assert_bytes(k, k0)
    for actual, expected in zip(cache, cache0):
        assert_bytes(actual, expected)

    for raw, w, rstd, rotated in ((x[:, :hq], qw, qr, q),
                                  (x[:, hq:hq+hk], kw, kr, k if k is not None else cache[0])):
        assert rstd.dtype == torch.float32 and rstd.device == musa
        assert rstd.shape == raw.shape[:2]
        ref = (raw.cpu().double().square().mean(-1) + eps).rsqrt()
        torch.testing.assert_close(rstd.cpu().double(), ref, rtol=1e-6, atol=0)
        # Reconstruct the actual output using only saved inputs and returned rstd.
        a, b = (raw.float() * rstd[..., None] * w.float()).chunk(2, dim=-1)
        cos, sin = table[pos, None].float().chunk(2, dim=-1)
        expected = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
        assert_bytes(rotated, expected.flatten(1).to(dtype))

    subset = ids[[10, 0, 3, 10, 4]]
    (_, _, qr_sub, kr_sub), _ = run(subset, True)
    assert_bytes(qr_sub, qr[subset])
    assert_bytes(kr_sub, kr[subset])


def test_empty_forward_rstd(musa):
    x = torch.empty((0, 5 * 128), device=musa, dtype=torch.bfloat16)
    w = x.new_ones(128)
    pos = torch.empty(0, device=musa, dtype=torch.int32)
    q, k, qr, kr = fused_qk_norm_rope(x, w, w, pos, w[None], 1, return_aux=True)
    assert q.shape == (0, 3 * 128) and k.shape == (0, 128)
    assert qr.shape == (0, 3) and kr.shape == (0, 1)
    assert qr.dtype == kr.dtype == torch.float32
