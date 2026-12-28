# SPDX-License-Identifier: Apache-2.0
"""p4_overlay_variant.py on a one-layer, two-expert dir: expert 0 moves K2 -> K3 from a part file, and the source
plan's "drafter" section (the drafter's EXL3 experts are hardlinked as they are) comes along into the new plan.

  python3 -m pytest scripts/quantize/test_overlay_variant.py -q
"""
import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "p4_overlay_variant.py")
DRAFTER = {"num_experts": 2, "layers": {"1": {"k": "33"}}}


def expert(l, e, k, fill):
    pre = f"layers.{l}.ffn.experts.{e}."
    out = {}
    for proj in ("w1", "w2", "w3"):
        out[pre + proj + ".trellis"] = torch.full((1, 1, 16 * k), fill, dtype=torch.int16)
        out[pre + proj + ".suh"] = torch.full((16,), float(fill), dtype=torch.float16)
    return out


def plan(ks, drafter=None):
    p = {"format": "exl3_moe_plan", "version": 1, "num_layers": 1, "num_experts": 2, "layers": {"0": {"k": ks}},
         "summary": {"hist": {}}}
    if drafter is not None:
        p["drafter"] = drafter
    return p


def build(tmp, src_drafter, mtp_file=True, new_drafter=None):
    src, p1, dst = tmp / "src", tmp / "p1", tmp / "dst"
    src.mkdir()
    p1.mkdir()
    save_file({**expert(0, 0, 2, 1), **expert(0, 1, 2, 2)}, str(src / "model-exl3-L00.safetensors"))
    if mtp_file:
        save_file({"mtp.0.ffn.experts.0.w1.trellis": torch.zeros(1, 1, 48, dtype=torch.int16)},
                  str(src / "model-exl3-mtp-experts.safetensors"))
    (src / "config.json").write_text("{}")
    (src / "exl3_moe_plan.json").write_text(json.dumps(plan("22", src_drafter)))
    save_file(expert(0, 0, 3, 7), str(p1 / "layer_00.part0.safetensors"))
    pf = tmp / "plan_new.json"
    pf.write_text(json.dumps(plan("32", new_drafter)))
    r = subprocess.run([sys.executable, SCRIPT, str(src), str(p1), str(pf), str(dst)], capture_output=True, text=True)
    return r, dst


def test_drafter_section_carried_from_src(tmp_path):
    r, dst = build(tmp_path, DRAFTER)
    assert r.returncode == 0, r.stderr
    out = json.load(open(dst / "exl3_moe_plan.json"))
    assert out["drafter"] == DRAFTER
    assert out["layers"]["0"]["k"] == "32"
    with safe_open(str(dst / "model-exl3-L00.safetensors"), "pt") as f:
        assert f.get_tensor("layers.0.ffn.experts.0.w1.trellis").shape[-1] == 48
        assert int(f.get_tensor("layers.0.ffn.experts.0.w1.trellis")[0, 0, 0]) == 7
        assert f.get_tensor("layers.0.ffn.experts.1.w1.trellis").shape[-1] == 32
    assert os.path.samefile(dst / "model-exl3-mtp-experts.safetensors",
                            tmp_path / "src" / "model-exl3-mtp-experts.safetensors")
    assert "drafter section from src" in r.stdout


def test_new_plan_drafter_section_wins(tmp_path):
    mine = {"num_experts": 2, "layers": {"1": {"k": "44"}}}
    r, dst = build(tmp_path, DRAFTER, new_drafter=mine)
    assert r.returncode == 0, r.stderr
    assert json.load(open(dst / "exl3_moe_plan.json"))["drafter"] == mine


def test_exl3_drafter_experts_without_a_section_stop(tmp_path):
    r, _ = build(tmp_path, None)
    assert r.returncode != 0
    assert "neither plan has a drafter section" in r.stderr


def test_no_drafter_anywhere_is_fine(tmp_path):
    r, dst = build(tmp_path, None, mtp_file=False)
    assert r.returncode == 0, r.stderr
    assert "drafter" not in json.load(open(dst / "exl3_moe_plan.json"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
