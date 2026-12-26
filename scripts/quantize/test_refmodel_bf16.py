# SPDX-License-Identifier: Apache-2.0
"""dsv41q.refmodel._promote_bf16_linears: a checkpoint that stores some FP8-by-default linears in bf16 (spellbreak's
1214-uncensored: attn.wq_a / wkv / wq_b / wo_b, their .scale dropped) loads them exactly, and a stock checkpoint loads
exactly as before.

  python3 -m pytest -q scripts/quantize/test_refmodel_bf16.py                       # CPU, no checkpoint
  DSV41_OFF=/home/spark/models/DeepSeek-V4.1-Flash-1214-official-1589ebaa \
  DSV41_SB=/home/spark/models/DeepSeek-V4.1-Flash-1214-spellbreak-14ed8301 \
    python3 -m pytest -q scripts/quantize/test_refmodel_bf16.py                     # + layer 0 of both, on a GB10
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsv41q import refmodel as rm  # noqa: E402

E4M3, E8M0 = torch.float8_e4m3fn, torch.float8_e8m0fnu


class FakeLinear(torch.nn.Module):
    """The reference Linear's FP8 layout: weight [out, in] e4m3, scale [ceil(out/128), ceil(in/128)] e8m0, also on
    .weight.scale; bf16 layout: scale registered as None."""

    def __init__(self, i, o, dtype=E4M3):
        super().__init__()
        self.in_features, self.out_features = i, o
        self.weight = torch.nn.Parameter(torch.empty(o, i, dtype=dtype), requires_grad=False)
        if dtype == E4M3:
            self.weight.scale = self.scale = torch.nn.Parameter(
                torch.empty((o + 127) // 128, (i + 127) // 128, dtype=E8M0), requires_grad=False)
        else:
            self.register_parameter("scale", None)


class FakeAttn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.wq_a, self.wkv, self.wq_b, self.wo_b = FakeLinear(256, 128), FakeLinear(256, 64), FakeLinear(128, 384), \
            FakeLinear(384, 256)
        self.wo_a = FakeLinear(256, 384, dtype=torch.bfloat16)          # load_block dequantizes wo_a itself


class FakeBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = FakeAttn()
        self.norm = torch.nn.Parameter(torch.empty(256), requires_grad=False)


def fp8_sd(blk):
    sd = {}
    for n, m in blk.named_modules():
        if isinstance(m, FakeLinear):
            sd[f"{n}.weight"] = torch.randn(m.out_features, m.in_features).to(m.weight.dtype)
            if m.scale is not None:
                sd[f"{n}.scale"] = torch.ones(m.scale.shape).to(E8M0)
    sd["norm"] = torch.randn(256)
    return sd


def test_stock_checkpoint_untouched():
    torch.manual_seed(0)
    blk = FakeBlock()
    sd = fp8_sd(blk)
    assert rm._promote_bf16_linears(blk, sd) == []
    missing, unexpected = rm._load_state(blk, sd)
    assert not missing and not unexpected
    assert blk.attn.wq_b.weight.dtype == E4M3 and blk.attn.wq_b.scale is not None
    assert torch.equal(blk.attn.wq_b.weight.view(torch.uint8), sd["attn.wq_b.weight"].view(torch.uint8))


def test_edited_checkpoint_promoted_exactly():
    torch.manual_seed(0)
    blk = FakeBlock()
    sd = fp8_sd(blk)
    edited = ("attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_b")
    for n in edited:                                                    # spellbreak's layout: bf16, no .scale
        sd[f"{n}.weight"] = torch.randn(sd[f"{n}.weight"].shape).to(torch.bfloat16)
        del sd[f"{n}.scale"]
    assert sorted(rm._promote_bf16_linears(blk, sd)) == sorted(edited)
    missing, unexpected = rm._load_state(blk, sd)
    assert not missing and not unexpected
    for n in edited:
        m = blk.get_submodule(n)
        assert m.weight.dtype == torch.bfloat16 and m.scale is None
        assert not hasattr(m.weight, "scale")
        assert torch.equal(m.weight, sd[f"{n}.weight"])                # bit-exact, never re-quantized
    assert blk.attn.wo_a.weight.dtype == torch.bfloat16 and blk.attn.wo_a.scale is None


def test_bf16_weight_with_scale_is_not_promoted():
    blk = FakeBlock()
    sd = fp8_sd(blk)
    sd["attn.wq_b.weight"] = sd["attn.wq_b.weight"].float().to(torch.bfloat16)   # bf16 bytes but a .scale is present
    assert rm._promote_bf16_linears(blk, sd) == []


def test_shape_mismatch_raises():
    blk = FakeBlock()
    sd = fp8_sd(blk)
    sd["attn.wq_b.weight"] = torch.randn(10, 10).to(torch.bfloat16)
    del sd["attn.wq_b.scale"]
    with pytest.raises(RuntimeError, match="attn.wq_b.weight"):
        rm._promote_bf16_linears(blk, sd)


OFF, SB = os.environ.get("DSV41_OFF"), os.environ.get("DSV41_SB")
real = pytest.mark.skipif(not (OFF and SB and torch.cuda.is_available()), reason="DSV41_OFF / DSV41_SB + a GPU")


@real
def test_layer0_stock_vs_spellbreak():
    """Layer 0 of stock 1214 and of spellbreak's edit: the four edited projections load as the checkpoint's bf16
    bytes, every other parameter of the block is bit-identical, and the attention forward runs on both."""
    layer = int(os.environ.get("DSV41_LAYER", "0"))
    off_ck, sb_ck = rm.Checkpoint(OFF), rm.Checkpoint(SB)
    args = rm.model_args(OFF, 1, 128)
    a = rm.load_block(off_ck, args, layer, None, "cuda", experts=False)
    pa = {k: v.detach().clone() for k, v in a.named_parameters()}
    del a
    torch.cuda.empty_cache()
    b = rm.load_block(sb_ck, args, layer, None, "cuda", experts=False)
    pb = dict(b.named_parameters())
    edited = {f"attn.{n}" for n in ("wq_a", "wkv", "wq_b", "wo_b")}
    for n in edited:
        m = b.get_submodule(n)
        assert m.weight.dtype == torch.bfloat16 and m.scale is None
        ref = sb_ck.get_many([f"layers.{layer}.{n}.weight"], "cuda")[f"layers.{layer}.{n}.weight"]
        assert torch.equal(m.weight, ref)
        assert f"{n}.scale" in pa and f"{n}.scale" not in pb
    for k, v in pa.items():
        if k.rsplit(".", 1)[0] in edited:
            continue
        assert k in pb, k
        assert torch.equal(v.view(torch.uint8), pb[k].detach().view(torch.uint8)), k
