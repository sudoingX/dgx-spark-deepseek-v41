# SPDX-License-Identifier: Apache-2.0
"""pack_onebox.py on a fake 2-layer x 4-expert checkpoint (layer 0 all K2, layer 1 mixed K2 / K3): records equal the
source trellis bytes in w1 | w3 | w2 order at their own K, plan.json holds every expert's K, scale files hold every non-trellis expert tensor, the index maps them there and drops the trellis keys, other
files are hardlinks.   python3 -m pytest -q test_pack_onebox.py"""
import json
import os
import subprocess
import sys

import torch
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
H, I, E, L = 5120, 2304, 4, 2


def kof(l, e):
    return 3 if (l == 1 and e % 2 == 1) else 2


def test_pack(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    g = torch.Generator().manual_seed(0)
    wm, truth = {}, {}
    for l in range(L):
        for part in (0, 1):
            t = {}
            for e in range(part, E, 2):
                for proj, r, c in (("w1", H, I), ("w3", H, I), ("w2", I, H)):
                    p = f"layers.{l}.ffn.experts.{e}.{proj}"
                    t[p + ".trellis"] = torch.randint(-32768, 32768, (r // 16, c // 16, 16 * kof(l, e)), dtype=torch.int16, generator=g)
                    t[p + ".suh"] = torch.randn(r, generator=g).half()
                    t[p + ".svh"] = torch.randn(c, generator=g).half()
                    t[p + ".mul1"] = torch.tensor(1, dtype=torch.int32)
            f = f"model-exl3-L{l:02d}-p{part}.safetensors"
            save_file(t, str(src / f))
            truth.update(t)
            wm.update({k: f for k in t})
    save_file({"embed.weight": torch.zeros(4)}, str(src / "model-00001-of-00001.safetensors"))
    wm["embed.weight"] = "model-00001-of-00001.safetensors"
    (src / "config.json").write_text("{}")
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps([[0.25] * E] * L))
    r = subprocess.run([sys.executable, os.path.join(HERE, "pack_onebox.py"), str(src), str(dst), "--prior", str(prior),
                        "--experts", str(E), "--num-layers", str(L), "--hash"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    unit = 3 * (H // 16) * (I // 16) * 16 * 2
    idx = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    assert not any(k.endswith(".trellis") for k in idx) and idx["embed.weight"] == "model-00001-of-00001.safetensors"
    for l in range(L):
        b = (dst / "experts" / f"experts-L{l:02d}.bin").read_bytes()
        assert len(b) == sum(kof(l, e) for e in range(E)) * unit
        off = 0
        for e in range(E):
            want = b"".join(truth[f"layers.{l}.ffn.experts.{e}.{p}.trellis"].numpy().tobytes() for p in ("w1", "w3", "w2"))
            assert b[off:off + len(want)] == want, f"layer {l} expert {e} record"
            off += len(want)
        sc = load_file(str(dst / f"model-exl3-L{l:02d}-scales.safetensors"))
        assert len(sc) == E * 9
        for k, v in sc.items():
            assert torch.equal(v, truth[k]) and idx[k] == f"model-exl3-L{l:02d}-scales.safetensors"
    assert os.stat(src / "config.json").st_ino == os.stat(dst / "config.json").st_ino
    cfg = json.loads((dst / "onebox.json").read_text())
    assert cfg["files"] == "experts/experts-L{:02d}.bin" and cfg["plan"] == "experts/plan.json"
    plan = json.loads((dst / "experts" / "plan.json").read_text())["layers"]
    assert plan["0"]["k"] == "2222" and plan["1"]["k"] == "2323"
    assert len((dst / "experts" / "SHA256").read_text().splitlines()) == L


def write_ckpt(d, kof_, seed, plan_extra=None):
    """A fake EXL3 dir: L layers x E experts in two part files each, trellis at kof_(l, e), exl3_moe_plan.json."""
    d.mkdir()
    g = torch.Generator().manual_seed(seed)
    wm, truth = {}, {}
    for l in range(L):
        for part in (0, 1):
            t = {}
            for e in range(part, E, 2):
                for proj, r, c in (("w1", H, I), ("w3", H, I), ("w2", I, H)):
                    p = f"layers.{l}.ffn.experts.{e}.{proj}"
                    t[p + ".trellis"] = torch.randint(-32768, 32768, (r // 16, c // 16, 16 * kof_(l, e)), dtype=torch.int16, generator=g)
                    t[p + ".suh"] = torch.randn(r, generator=g).half()
                    t[p + ".svh"] = torch.randn(c, generator=g).half()
                    t[p + ".mul1"] = torch.tensor(1, dtype=torch.int32)
            f = f"model-exl3-L{l:02d}-p{part}.safetensors"
            save_file(t, str(d / f))
            truth.update(t)
            wm.update({k: f for k in t})
    save_file({"embed.weight": torch.zeros(4)}, str(d / "model-00001-of-00001.safetensors"))
    wm["embed.weight"] = "model-00001-of-00001.safetensors"
    (d / "config.json").write_text("{}")
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    plan = {"format": "exl3_moe_plan", "version": 1, "num_layers": L, "num_experts": E,
            "layers": {str(l): {"k": "".join(str(kof_(l, e)) for e in range(E))} for l in range(L)}}
    plan.update(plan_extra or {})
    (d / "exl3_moe_plan.json").write_text(json.dumps(plan))
    return truth


DRAFTER = {"num_experts": 2, "layers": {"2": {"k": "33"}}}


def test_pack_plan_from_two_dirs(tmp_path):
    """--plan + --extra: each expert from the first dir holding it at the plan's K (src first), its scales from the
    same dir; exl3_moe_plan.json = the plan + src's drafter section (src's own plan is not hardlinked)."""
    v21 = lambda l, e: 3 if (l == 1 or e % 2 == 0) else 2           # noqa: E731  layer 0 "3232", layer 1 "3333"
    src_t = write_ckpt(tmp_path / "src", v21, 1, {"drafter": DRAFTER})
    k2_t = write_ckpt(tmp_path / "k2", lambda l, e: 2, 2)
    want = {0: "2222", 1: "3232"}
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps({"format": "exl3_moe_plan", "version": 1, "num_layers": L, "num_experts": E,
                              "layers": {str(l): {"k": want[l]} for l in range(L)}, "summary": {"lam": 0.001}}))
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps([[0.25] * E] * L))
    dst = tmp_path / "dst"
    r = subprocess.run([sys.executable, os.path.join(HERE, "pack_onebox.py"), str(tmp_path / "src"), str(dst), "--prior",
                        str(prior), "--plan", str(pf), "--extra", str(tmp_path / "k2"), "--experts", str(E),
                        "--num-layers", str(L)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    unit = 3 * (H // 16) * (I // 16) * 16 * 2
    for l in range(L):
        b = (dst / "experts" / f"experts-L{l:02d}.bin").read_bytes()
        assert len(b) == sum(int(c) for c in want[l]) * unit
        sc = load_file(str(dst / f"model-exl3-L{l:02d}-scales.safetensors"))
        off = 0
        for e in range(E):
            k = int(want[l][e])
            t = src_t if v21(l, e) == k else k2_t                  # src first when both hold it
            rec = b"".join(t[f"layers.{l}.ffn.experts.{e}.{p}.trellis"].numpy().tobytes() for p in ("w1", "w3", "w2"))
            assert b[off:off + len(rec)] == rec, f"layer {l} expert {e} record"
            off += len(rec)
            for p in ("w1", "w3", "w2"):
                for kind in ("suh", "svh", "mul1"):
                    key = f"layers.{l}.ffn.experts.{e}.{p}.{kind}"
                    assert torch.equal(sc[key], t[key]), key
    plan = json.loads((dst / "exl3_moe_plan.json").read_text())
    assert {l: plan["layers"][str(l)]["k"] for l in range(L)} == want and plan["drafter"] == DRAFTER
    assert os.stat(tmp_path / "src" / "exl3_moe_plan.json").st_ino != os.stat(dst / "exl3_moe_plan.json").st_ino
    assert json.loads((dst / "experts" / "plan.json").read_text())["layers"]["1"]["k"] == "3232"
    assert os.stat(tmp_path / "src" / "config.json").st_ino == os.stat(dst / "config.json").st_ino


def test_pack_plan_k_nobody_holds_stops(tmp_path):
    write_ckpt(tmp_path / "src", lambda l, e: 3, 1)
    write_ckpt(tmp_path / "k2", lambda l, e: 2, 2)
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps({"layers": {"0": {"k": "2342"}, "1": {"k": "2222"}}}))
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps([[0.25] * E] * L))
    r = subprocess.run([sys.executable, os.path.join(HERE, "pack_onebox.py"), str(tmp_path / "src"), str(tmp_path / "dst"),
                        "--prior", str(prior), "--plan", str(pf), "--extra", str(tmp_path / "k2"), "--experts", str(E),
                        "--num-layers", str(L)], capture_output=True, text=True)
    assert r.returncode != 0 and "layer 0 expert 2: K4" in r.stderr
