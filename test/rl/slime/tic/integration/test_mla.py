"""MUSA tests for absorbed MQA forward + MHA 192/128 backward MLA alignment."""

import pytest
import torch

from .checks import assert_bytes


def _build_packed_seq_params(seqlens: list[int]):
    from megatron.core.packed_seq_params import PackedSeqParams

    cu = [0]
    for s in seqlens:
        cu.append(cu[-1] + s)
    cu_t = torch.tensor(cu, dtype=torch.int32, device="musa")
    max_s = max(seqlens)
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_t,
        cu_seqlens_kv=cu_t,
        max_seqlen_q=max_s,
        max_seqlen_kv=max_s,
    )


def _fp32_causal_mha_ref(q_nope, q_pe, c_kv, k_pe, kv_up_w, cu_seqlens, softmax_scale):
    """Exact FP32 reference MLA attention over packed THD sequences."""
    t, num_heads, d_nope = q_nope.shape
    d_v = kv_up_w.shape[0] // num_heads - d_nope
    kv = torch.matmul(c_kv.float(), kv_up_w.float().t()).view(t, num_heads, d_nope + d_v)
    k_nope, v = torch.split(kv, [d_nope, d_v], dim=-1)
    q = torch.cat((q_nope.float(), q_pe.float()), dim=-1)
    k = torch.cat((k_nope, k_pe.float().expand(-1, num_heads, -1)), dim=-1)

    outs = []
    cu = cu_seqlens.tolist()
    for start, end in zip(cu[:-1], cu[1:]):
        qs = q[start:end].transpose(0, 1)  # [H, S, 192]
        ks = k[start:end].transpose(0, 1)  # [H, S, 192]
        vs = v[start:end].transpose(0, 1)  # [H, S, 128]
        scores = torch.matmul(qs, ks.transpose(-1, -2)) * softmax_scale
        s_len = end - start
        mask = torch.triu(torch.ones(s_len, s_len, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, vs).transpose(0, 1))
    return torch.cat(outs, dim=0)


def _sglang_absorb_kvcache_ref(
    q_nope, q_pe, c_kv, k_pe, kv_up_w, cu_seqlens, max_seqlen, softmax_scale, page_size=64
):
    """Mirror SGLang forward_absorb + _flash_attn_mla_with_kvcache on identical inputs."""
    from mate.mha_interface import flash_attn_with_kvcache

    num_heads, d_nope = q_nope.shape[1], q_nope.shape[2]
    d_v = kv_up_w.shape[0] // num_heads - d_nope
    d_lora = c_kv.shape[-1]
    d_rope = q_pe.shape[-1]

    # HACK(@dinglei): for rl align
    # Exact layout from sglang deepseek_weight_loader.py:569-590 & forward_mla.py:369-371, 648-651
    w_kc, w_vc = kv_up_w.unflatten(0, (-1, d_nope + d_v)).split([d_nope, d_v], dim=1)
    w_kc = w_kc.transpose(1, 2).contiguous().transpose(1, 2)
    w_vc = w_vc.contiguous().transpose(1, 2)

    q_nope_out = torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1)

    cu = cu_seqlens.tolist()
    seqlens = [b - a for a, b in zip(cu[:-1], cu[1:])]
    pages_per_seq = [(s + page_size - 1) // page_size for s in seqlens]
    total_pages = sum(pages_per_seq)
    max_pages = max(pages_per_seq)

    k_cache = k_pe.new_zeros((total_pages, page_size, 1, d_rope))
    v_cache = c_kv.new_zeros((total_pages, page_size, 1, d_lora))
    page_table = torch.zeros((len(seqlens), max_pages), dtype=torch.int32, device=q_nope.device)

    page_cursor = 0
    for b, (start, end, n_pages) in enumerate(zip(cu[:-1], cu[1:], pages_per_seq)):
        s = end - start
        for p_idx in range(n_pages):
            phys_p = page_cursor + p_idx
            page_table[b, p_idx] = phys_p
            tok_lo = p_idx * page_size
            tok_hi = min(tok_lo + page_size, s)
            k_cache[phys_p, : tok_hi - tok_lo] = k_pe[start + tok_lo : start + tok_hi]
            v_cache[phys_p, : tok_hi - tok_lo, 0] = c_kv[start + tok_lo : start + tok_hi]
        page_cursor += n_pages

    seqlens_t = torch.tensor(seqlens, dtype=torch.int32, device=q_nope.device)
    o_latent = flash_attn_with_kvcache(
        q=q_pe.contiguous(),
        k_cache=k_cache,
        v_cache=v_cache,
        qv=q_nope_out.contiguous(),
        page_table=page_table,
        cache_seqlens=seqlens_t,
        cu_seqlens_q=cu_seqlens,
        max_seqlen_q=max_seqlen,
        softmax_scale=softmax_scale,
        causal=True,
        scheduler_metadata=None,
        num_splits=1,
        pack_gqa=None,
        return_softmax_lse=False,
    )
    return torch.bmm(o_latent.transpose(0, 1), w_vc).transpose(0, 1).contiguous()
    # HACK END


def _mqa_inputs(seqlens, amplitude):
    num_heads, d_nope, d_rope, d_lora, d_v = 32, 128, 64, 512, 128
    t = sum(seqlens)
    packed = _build_packed_seq_params(seqlens)
    scale = (d_nope + d_rope) ** -0.5
    options = dict(device="musa", dtype=torch.bfloat16)
    inputs = (
        torch.randn(t, num_heads, d_nope, **options) * amplitude,
        torch.randn(t, num_heads, d_rope, **options) * amplitude,
        torch.randn(t, d_lora, **options) * amplitude,
        torch.randn(t, 1, d_rope, **options) * amplitude,
        torch.randn(num_heads * (d_nope + d_v), d_lora, **options) * 0.05,
    )
    return inputs, packed, scale


def _absorbed_mqa(inputs, packed, scale):
    from musa_titan.megatron.core.transformer.multi_latent_attention import _AbsorbedMLAMQAAttention

    return _AbsorbedMLAMQAAttention.apply(
        *inputs,
        packed.cu_seqlens_q,
        packed.cu_seqlens_kv,
        packed.max_seqlen_q,
        packed.max_seqlen_kv,
        scale,
    )


@pytest.mark.parametrize("seqlens", [[17, 64, 129, 200], [1, 63, 64, 65, 128]])
def test_absorbed_mqa_matches_sglang_reference(seqlens):
    torch.manual_seed(42)
    inputs, packed, scale = _mqa_inputs(seqlens, amplitude=0.5)
    actual = _absorbed_mqa(inputs, packed, scale)
    expected = _sglang_absorb_kvcache_ref(*inputs, packed.cu_seqlens_q, packed.max_seqlen_q, scale)
    assert_bytes(actual, expected)


@pytest.mark.parametrize("seqlens", [[17, 64, 129, 200], [1, 63, 64, 65, 128]])
def test_absorbed_mqa_forward_accuracy(seqlens):
    torch.manual_seed(42)
    inputs, packed, scale = _mqa_inputs(seqlens, amplitude=0.5)
    actual = _absorbed_mqa(inputs, packed, scale)
    expected = _fp32_causal_mha_ref(*inputs, packed.cu_seqlens_q, scale)
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)


def _assert_gradient(name, grad):
    assert grad is not None, name
    assert grad.isfinite().all(), name
    assert grad.count_nonzero(), name


@pytest.fixture
def mla_backward():
    # HACK(@dinglei): for rl align
    # Run backward on the caller thread so batch-invariant muDNN GEMMs have a MUSA context.
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        yield
    # HACK END


def test_absorbed_mqa_backward_accuracy(mla_backward):
    torch.manual_seed(123)
    inputs, packed, scale = _mqa_inputs([17, 64, 129, 200], amplitude=0.3)
    for tensor in inputs:
        tensor.requires_grad_()
    out = _absorbed_mqa(inputs, packed, scale)
    dout = torch.randn_like(out) * 0.2
    grads = torch.autograd.grad(out, inputs, dout)

    ref_inputs = [x.detach().float().requires_grad_() for x in inputs]
    ref_out = _fp32_causal_mha_ref(*ref_inputs, packed.cu_seqlens_q, scale)
    ref_grads = torch.autograd.grad(ref_out, ref_inputs, dout.float())
    names = ("q_nope", "q_pe", "c_kv", "k_pe", "kv_up_w")
    for name, got, expected in zip(names, grads, ref_grads, strict=True):
        _assert_gradient(name, got)
        _assert_gradient(name, expected)
        torch.testing.assert_close(got.float(), expected, atol=3e-2, rtol=3e-2)


def test_absorbed_mqa_sequence_isolation():
    torch.manual_seed(123)
    seqlens = [17, 64, 129, 200]
    inputs, packed, scale = _mqa_inputs(seqlens, amplitude=0.3)
    out = _absorbed_mqa(inputs, packed, scale)
    start, end = sum(seqlens[:2]), sum(seqlens[:3])
    q_nope, q_pe, c_kv, k_pe, kv_up_w = inputs
    perturbed = c_kv.clone()
    perturbed[start:end] += 3.0
    changed = _absorbed_mqa((q_nope, q_pe, perturbed, k_pe, kv_up_w), packed, scale)
    assert not torch.equal(changed[start:end], out[start:end])
    assert_bytes(changed[:start], out[:start])
    assert_bytes(changed[end:], out[end:])


def build_mla_layer(recompute=False):
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TEDotProductAttention,
        TELayerNormColumnParallelLinear,
        TELinear,
        TERowParallelLinear,
    )
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.multi_latent_attention import (
        MLASelfAttention,
        MLASelfAttentionSubmodules,
    )
    from megatron.core.transformer.transformer_config import MLATransformerConfig

    config = MLATransformerConfig(
        num_layers=1,
        hidden_size=2048,
        num_attention_heads=32,
        kv_lora_rank=512,
        q_lora_rank=None,
        qk_head_dim=128,
        qk_pos_emb_head_dim=64,
        v_head_dim=128,
        qk_layernorm=True,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        apply_rope_fusion=False,
        rotary_base=1000000,
        rotary_scaling_factor=1.0,
        mscale=1.0,
        mscale_all_dim=1.0,
        rope_type="yarn",
        attention_softmax_in_fp32=True,
        gradient_accumulation_fusion=False,
        use_cpu_initialization=False,
        recompute_granularity="selective" if recompute else None,
        recompute_modules=["core_attn"] if recompute else None,
    )
    submodules = MLASelfAttentionSubmodules(
        linear_q_proj=TEColumnParallelLinear,
        linear_q_down_proj=TELinear,
        linear_q_up_proj=TELayerNormColumnParallelLinear,
        linear_kv_down_proj=TELinear,
        linear_kv_up_proj=TELayerNormColumnParallelLinear,
        core_attention=TEDotProductAttention,
        linear_proj=TERowParallelLinear,
        q_layernorm=IdentityOp,
        kv_layernorm=IdentityOp,
    )

    return MLASelfAttention(config, submodules, layer_number=1, attn_mask_type=AttnMaskType.causal).to(
        device="musa", dtype=torch.bfloat16
    )


def _layer_gradients(layer, hidden):
    grads = {name: param.grad for name, param in layer.named_parameters()}
    grads["hidden"] = hidden.grad
    for name, grad in grads.items():
        _assert_gradient(name, grad)
    return grads


def test_mla_layer_forward_and_gradients(megatron_dist_env, mla_backward, monkeypatch):
    from mate.mha_interface import flash_attn_varlen_func
    from musa_titan.megatron.core.transformer import multi_latent_attention as mla

    torch.manual_seed(2026)
    attn_ref = build_mla_layer()
    attn_mqa = build_mla_layer()
    config = attn_ref.config
    attn_mqa.load_state_dict(attn_ref.state_dict())

    seqlens = [17, 64, 129, 200]
    t = sum(seqlens)
    packed = _build_packed_seq_params(seqlens)

    hidden = torch.randn(t, 1, config.hidden_size, device="musa", dtype=torch.bfloat16)
    hidden_ref = (hidden * 0.2).requires_grad_()
    hidden_mqa = hidden_ref.detach().clone().requires_grad_()
    dout = torch.randn_like(hidden_ref) * 0.1

    # HACK(@dinglei): for rl align
    # Use Mutlass for the native MHA reference on MUSA.
    def _mha_varlen_core_attn(query, key, value, attention_mask, packed_seq_params=None, **kwargs):
        return flash_attn_varlen_func(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            packed_seq_params.cu_seqlens_q,
            packed_seq_params.cu_seqlens_kv,
            packed_seq_params.max_seqlen_q,
            packed_seq_params.max_seqlen_kv,
            softmax_scale=attn_ref.softmax_scale,
            causal=True,
            backend="mutlass",
            num_splits=1,
            pack_gqa=False,
        )

    attn_ref._run_core_attention = _mha_varlen_core_attn
    attn_ref.get_query_key_value_tensors = mla._get_query_key_value_tensors.__wrapped__.__get__(attn_ref)

    # Native MLA supplies YaRN angles. Build the reference table independently of the cached path.
    angles, mscale = attn_ref.rotary_pos_emb.get_emb(max(seqlens))
    angles = angles[:, 0, 0, : config.qk_pos_emb_head_dim // 2]
    table = (torch.cat((angles.cos(), angles.sin()), dim=-1) * mscale).bfloat16()
    monkeypatch.setattr(attn_ref.rotary_pos_emb, "forward", lambda *args, **kwargs: (table, 1.0))
    # HACK END
    out_ref, _ = attn_ref(hidden_ref, None, packed_seq_params=packed)
    out_ref.backward(dout)

    proj = attn_mqa.linear_kv_up_proj
    state_keys = set(attn_mqa.state_dict())
    params = dict(attn_mqa.named_parameters())

    def reject_kv_expansion(*args, **kwargs):
        pytest.fail("packed THD forward expanded KV")

    monkeypatch.setattr(proj, "forward", reject_kv_expansion)

    out_mqa, _ = attn_mqa(hidden_mqa, None, packed_seq_params=packed)
    out_mqa.backward(dout)
    assert proj._musa_titan_kv_norm.weight is proj.layer_norm_weight
    assert set(attn_mqa.state_dict()) == state_keys
    current = dict(attn_mqa.named_parameters())
    assert current.keys() == params.keys()
    assert all(current[name] is param for name, param in params.items())

    torch.testing.assert_close(out_mqa.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    actual = _layer_gradients(attn_mqa, hidden_mqa)
    expected = _layer_gradients(attn_ref, hidden_ref)
    assert actual.keys() == expected.keys()
    assert {
        "linear_q_proj.weight",
        "linear_kv_down_proj.weight",
        "linear_kv_up_proj.layer_norm_weight",
        "linear_kv_up_proj.weight",
        "linear_proj.weight",
    } <= actual.keys()
    for name, grad in actual.items():
        torch.testing.assert_close(grad.float(), expected[name].float(), atol=3e-2, rtol=3e-2)


def test_mla_recompute_consistency(megatron_dist_env, mla_backward):
    torch.manual_seed(99)
    attn_ckpt = build_mla_layer(recompute=True)
    assert attn_ckpt.checkpoint_core_attention is True

    seqlens = [17, 64]
    t = sum(seqlens)
    packed = _build_packed_seq_params(seqlens)
    hidden = torch.randn(t, 1, attn_ckpt.config.hidden_size, device="musa", dtype=torch.bfloat16)
    x1 = (hidden * 0.2).requires_grad_()
    x2 = x1.detach().clone().requires_grad_()
    dout = torch.randn_like(x1) * 0.1

    out_ckpt, _ = attn_ckpt(x1, None, packed_seq_params=packed)
    out_ckpt.backward(dout)
    grads_ckpt = {name: grad.clone() for name, grad in _layer_gradients(attn_ckpt, x1).items()}

    attn_ckpt.zero_grad(set_to_none=True)
    attn_ckpt.checkpoint_core_attention = False
    out_plain, _ = attn_ckpt(x2, None, packed_seq_params=packed)
    out_plain.backward(dout)

    grads_plain = _layer_gradients(attn_ckpt, x2)
    assert_bytes(out_ckpt, out_plain)
    assert grads_ckpt.keys() == grads_plain.keys()
    for name, grad in grads_ckpt.items():
        assert_bytes(grad, grads_plain[name])
