# SPDX-License-Identifier: Apache-2.0
"""onebox serve dir (DeepSeek-V4.1-Flash on one DGX Spark, v2.2; README "One Spark: experts from the SSD") from an EXL3 checkpoint
(p4_overlay_variant's output, all-K2 or mixed K): every file except the backbone expert files and the index is
hardlinked; each MoE layer's experts become
  experts/experts-LXX.bin            384 records of [w1 | w3 | w2] trellis bytes back to back in expert order (K x
                                     4,423,680 B each), what vllm_exl3_moe's expert_disk streams into its pool
  model-exl3-LXX-scales.safetensors  the same experts' suh / svh / mul1 tensors (resident in the serve)
plus model.safetensors.index.json (trellis keys dropped, the rest re-mapped), experts/prior.json (routing shares from
the calibration routing counts), experts/plan.json (every expert's K, read from its trellis shapes) and onebox.json
(VLLM_EXL3_MOE_DISK points at it). Runs as root in the build image
(hardlinks to root-owned files); no GPU.

--plan PLAN [--extra DIR ...]: experts at the plan's K, each from the first of src and the extra dirs that holds it at
that K (its scales from the same dir), so a mixed plan packs straight from v2.1's dir + the all-K2 dir with no
p4_overlay_variant pass; exl3_moe_plan.json is then the plan plus src's "drafter" section (not src's own plan).

  python3 pack_onebox.py /models/dsv41-onebox-1214-k2 /models/dsv41-onebox-1214 --prior prior_1214.json [--pool-gib 80]
  python3 pack_onebox.py /models/<v2.1> /models/<serve> --prior prior_1214.json --plan plan_1214_onebox_r001.json \
      --extra /models/dsv41-onebox-1214-k2
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXPERT = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.(\w+)$")
H, I, E, LAYERS = 5120, 2304, 384, 40


def backbone(k):
    m = EXPERT.match(k)
    return m if m and int(m.group(1)) < LAYERS else None


def trellis_k(head, key, rows, cols):
    shp = tuple(head.get_slice(key).get_shape())
    if shp[:2] != (rows // 16, cols // 16) or shp[2] % 16:
        raise SystemExit(f"{key}: shape {shp}, want ({rows // 16}, {cols // 16}, 16K)")
    return shp[2] // 16


def plan_ks(plan, l):
    x = plan["layers"][str(l)]
    k, kd = x["k"], x.get("k_down", x["k"])
    if len(k) != E or k != kd or not k.isdigit():
        raise SystemExit(f"plan layer {l}: want {E} whole K digits with k_down == k")
    return [int(c) for c in k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--prior", required=True, help="[40][384] routing shares (json)")
    ap.add_argument("--pool-gib", type=float, default=80.0)
    ap.add_argument("--layers", default="", help="pack only these, e.g. 0-19 (resume)")
    ap.add_argument("--hash", action="store_true", help="sha256 of every bin into experts/SHA256")
    ap.add_argument("--plan", help="pack experts at this plan's K (exl3_moe_plan json)")
    ap.add_argument("--extra", action="append", default=[], help="with --plan: another dir to take experts from")
    ap.add_argument("--experts", type=int, default=E, help=argparse.SUPPRESS)      # tests: a small fake checkpoint
    ap.add_argument("--num-layers", type=int, default=LAYERS, help=argparse.SUPPRESS)
    a = ap.parse_args()
    globals().update(E=a.experts, LAYERS=a.num_layers)
    lo, hi = (int(x) for x in a.layers.split("-")) if a.layers else (0, LAYERS - 1)
    src, dst = a.src, a.dst
    if a.extra and not a.plan:
        raise SystemExit("--extra needs --plan")
    mplan = json.load(open(a.plan)) if a.plan else None
    os.makedirs(os.path.join(dst, "experts"), exist_ok=True)
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    efiles = {f for k, f in wm.items() if backbone(k)}
    dirs = [src] + a.extra
    wms = [wm] + [json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"] for d in a.extra]
    skip = {"model.safetensors.index.json"} | ({"exl3_moe_plan.json"} if mplan else set())
    for name in sorted(os.listdir(src)):
        if name in efiles or name in skip or os.path.exists(os.path.join(dst, name)):
            continue
        p = os.path.join(src, name)
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(dst, name), copy_function=os.link)
        else:
            os.link(p, os.path.join(dst, name))
    unit = 3 * (H // 16) * (I // 16) * 16 * 2                # record bytes per bit of K
    new_wm = {k: f for k, f in wm.items() if not backbone(k)}
    t0 = time.time()
    kplan = {}
    for l in range(LAYERS):
        where = {k: f for k, f in wm.items() if (m := backbone(k)) and int(m.group(1)) == l}
        wheres = [where] + [{k: f for k, f in w.items() if (m := backbone(k)) and int(m.group(1)) == l} for w in wms[1:]]
        # every expert's K from its trellis shapes (int16 [rows/16, cols/16, 16K]) in each dir; gate, up and down share
        # one K; without --plan every expert comes from src at its own K
        want = plan_ks(mplan, l) if mplan else None
        ks, srcof = [], []
        heads = [{f: safe_open(os.path.join(d, f), "pt") for f in sorted(set(w.values()))} for d, w in zip(dirs, wheres)]
        for e in range(E):
            got = None
            for i in range(len(dirs)):
                kk = {trellis_k(heads[i][wheres[i][key]], key, rows, cols)
                      for proj, rows, cols in (("w1", H, I), ("w3", H, I), ("w2", I, H))
                      for key in (f"layers.{l}.ffn.experts.{e}.{proj}.trellis",)}
                if len(kk) != 1:
                    raise SystemExit(f"layer {l} expert {e}: gate / up / down at different K {sorted(kk)} in {dirs[i]}")
                k = kk.pop()
                if want is None or k == want[e]:
                    got = (k, i)
                    break
            if got is None:
                raise SystemExit(f"layer {l} expert {e}: K{want[e]} is in none of {dirs}")
            ks.append(got[0])
            srcof.append(got[1])
        del heads
        kplan[l] = ks
        sf = f"model-exl3-L{l:02d}-scales.safetensors"
        binp = os.path.join(dst, "experts", f"experts-L{l:02d}.bin")
        skeys = [k for k in where if not k.endswith(".trellis")]
        for k in skeys:
            new_wm[k] = sf
        if not lo <= l <= hi:
            continue
        hs = [{f: safe_open(os.path.join(d, f), "pt") for f in sorted(set(w.values()))} for d, w in zip(dirs, wheres)]
        scales = {}
        with open(binp + ".tmp", "wb") as out:
            for e in range(E):
                h, w = hs[srcof[e]], wheres[srcof[e]]
                for proj, rows, cols in (("w1", H, I), ("w3", H, I), ("w2", I, H)):
                    key = f"layers.{l}.ffn.experts.{e}.{proj}.trellis"
                    t = h[w[key]].get_tensor(key)
                    want = (rows // 16, cols // 16, 16 * ks[e])
                    if tuple(t.shape) != want or t.dtype != torch.int16:
                        raise SystemExit(f"{key}: {tuple(t.shape)} {t.dtype}, want {want} int16")
                    out.write(t.contiguous().numpy().tobytes())
                    for kind in ("suh", "svh", "mul1"):
                        kk = f"layers.{l}.ffn.experts.{e}.{proj}.{kind}"
                        scales[kk] = h[w[kk]].get_tensor(kk).contiguous()
            out.flush()
            os.fsync(out.fileno())
            os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        size = sum(ks) * unit
        if os.path.getsize(binp + ".tmp") != size:
            raise SystemExit(f"layer {l}: {os.path.getsize(binp + '.tmp')} B, want {size}")
        os.replace(binp + ".tmp", binp)
        if set(scales) != set(skeys):
            raise SystemExit(f"layer {l}: scale keys differ from the index's")
        save_file(scales, os.path.join(dst, sf), metadata={"format": "pt"})
        del hs
        hist = {k: ks.count(k) for k in sorted(set(ks))}
        frm = f", {sum(1 for i in srcof if i)} from --extra" if mplan else ""
        print(f"layer {l:2d}: {E} records {hist}{frm} ({size / 1e9:.2f} GB) + {len(scales)} scale tensors, "
              f"{time.time() - t0:.0f} s", flush=True)
    idx["weight_map"] = dict(sorted(new_wm.items()))
    allk = sorted({k for ks in kplan.values() for k in ks})
    idx.setdefault("metadata", {})["onebox"] = f"experts/experts-LXX.bin, K {allk}, K x {unit} B records"
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump(idx, f, indent=2)
    pr = json.load(open(a.prior))
    if len(pr) != LAYERS or any(len(r) != E for r in pr):
        raise SystemExit(f"prior must be [{LAYERS}][{E}]")
    json.dump(pr, open(os.path.join(dst, "experts", "prior.json"), "w"))
    plan = {"format": "exl3_moe_plan", "version": 1, "codebook": "mul1", "num_layers": LAYERS, "num_experts": E,
            "hidden_size": H, "moe_intermediate_size": I,
            "layers": {str(l): {"k": "".join(str(k) for k in kplan[l])} for l in range(LAYERS)}}
    json.dump(plan, open(os.path.join(dst, "experts", "plan.json"), "w"), indent=1)
    if mplan:
        # the serve's MoE plan: the given plan, plus src's drafter section (the drafter's files are hardlinked from src)
        mp = json.load(open(a.plan))
        sp = os.path.join(src, "exl3_moe_plan.json")
        old = json.load(open(sp)) if os.path.exists(sp) else {}
        if "drafter" not in mp and "drafter" in old:
            mp["drafter"] = old["drafter"]
        with open(os.path.join(dst, "exl3_moe_plan.json"), "w") as f:
            json.dump(mp, f, indent=1)
    # half_life 64: the cache-score half-life in tokens, picked on fresh prompts (BENCHMARKS.md "v2.2: the expert pool's settings";
    # 8-128 a plateau; on 42 prompts the tuning never saw, x1.46 per prompt over the old 32,768, texts identical)
    cfg = {"plan": "experts/plan.json", "num_layers": LAYERS, "num_experts": E, "files": "experts/experts-L{:02d}.bin", "prior": "experts/prior.json",
           "pool_gib": a.pool_gib, "half_life": 64, "prior_tokens": 8192, "queue_depth": 128, "chunk_kib": 1024,
           "host_alloc": True, "spin_ms": 1000, "max_ids": 131072}
    json.dump(cfg, open(os.path.join(dst, "onebox.json"), "w"), indent=1)
    if a.hash:
        with open(os.path.join(dst, "experts", "SHA256"), "w") as f:
            for l in range(LAYERS):
                p = os.path.join(dst, "experts", f"experts-L{l:02d}.bin")
                h = hashlib.sha256()
                with open(p, "rb") as g:
                    while b := g.read(64 << 20):
                        h.update(b)
                f.write(f"{h.hexdigest()}  experts/experts-L{l:02d}.bin\n")
    for root, dirs, files in os.walk(dst):
        for n in dirs + files:
            os.chmod(os.path.join(root, n), 0o755 if n in dirs else 0o644)
    print(f"done: {dst} ({time.time() - t0:.0f} s); VLLM_EXL3_MOE_DISK={dst}/onebox.json")


if __name__ == "__main__":
    main()
