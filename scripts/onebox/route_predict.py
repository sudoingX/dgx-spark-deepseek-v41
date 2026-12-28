#!/usr/bin/env python3
"""Routing prediction study for the one-Spark decode prefetch (v2.2, README "One Spark: experts from the SSD").

The onebox serve reads a layer's missing experts from NVMe only after that layer's router has picked them, so decode
waits on the disk 35-65% of the time. If layer T's experts can be guessed before layer T runs, the reads can overlap
compute. This runs a checkpoint layer by layer over a text panel (the KLD runner's Streamer, the served EXL3 pack via
--exl3-ckpt), records every token's real top-k at every layer, and scores guesses made before layer T runs:

  cur1   gate_T on layer T-1's MoE input        (ready once T-1's MoE input is: lead = T-1's MoE + T's attention)
  cur2   gate_T on layer T-2's MoE input        (one more layer of lead)
  skip   gate_T on layer T's MoE input rebuilt from T-1's output with T's attention (and engram) left out
         (lead = T's attention)
  prev   the same layer's real experts at the previous position of the sequence
  prior  the static hot list (prior_1214.json), the same for every token

Scores per layer and overall:
  recall@m       share of the real top-k inside the guess's first m
  miss coverage  against a static cache (the experts with the highest prior that fit --pool-gib at the plan's sizes):
                 share of the real misses the guess's first m covers, and bytes a token read for nothing (guessed,
                 not resident, not used)

Writes <out>/route_predict.json, <out>/routing.safetensors (real ids [N, layers, k] int16, sequence offsets) and, with
--save-x N, <out>/x_samples/layer_XX.safetensors (N fixed token rows of each layer's MoE input, for learned predictors).

  python3 route_predict.py /model panel.safetensors panel_index.json /out --exl3-ckpt /models/<serve-ckpt> \
      --prior prior_1214.json --plan plan.json --pool-gib 80
"""
import argparse
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "quantize"))

REC_BYTES_PER_K = 4423680          # one expert record (w1, w3, w2 trellis + scales) per bit of K
M_LIST = (6, 8, 12, 16, 24)
M_MAX = max(M_LIST)


# -- pure parts (tested without a GPU checkpoint: test_route_predict.py) -----------------------------------------------------------
def gate_scores(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, score_func: str, temp: float) -> torch.Tensor:
    """The official Gate's selection score (inference/model.py): f(x W^T / temp) + bias, fp32."""
    s = torch.nn.functional.linear(x.float(), w.float()) / temp
    if score_func == "softmax":
        s = s.softmax(dim=-1)
    elif score_func == "sigmoid":
        s = s.sigmoid()
    else:
        s = torch.nn.functional.softplus(s).sqrt()
    return s + bias.float()


def ranked(scores: torch.Tensor, m: int = M_MAX) -> torch.Tensor:
    return scores.topk(m, dim=-1)[1]


def static_resident(prior: list, sizes: list, pool_bytes: int) -> list:
    """Per layer bool [E]: experts in order of routing share per byte (the engine's class_slots / onebox_allocate.py
    static cache model) while they fit pool_bytes, all layers ranked together."""
    items = sorted(((p / sizes[l][e], l, e) for l, row in enumerate(prior) for e, p in enumerate(row)), reverse=True)
    res = [torch.zeros(len(row), dtype=torch.bool) for row in prior]
    used = 0
    for _, l, e in items:
        if used + sizes[l][e] > pool_bytes:
            continue
        res[l][e] = True
        used += sizes[l][e]
    return res


class Score:
    """Running sums for one predictor on one layer."""

    def __init__(self):
        self.n = 0
        self.hit = {m: 0 for m in M_LIST}
        self.miss = 0
        self.miss_bytes = 0
        self.cov = {m: 0 for m in M_LIST}
        self.cov_bytes = {m: 0 for m in M_LIST}
        self.waste_bytes = {m: 0 for m in M_LIST}
        self.seen = set()                              # widths m this predictor was scored at

    def add(self, pred: torch.Tensor, actual: torch.Tensor, resident: torch.Tensor, size: torch.Tensor,
            valid: torch.Tensor | None = None):
        """pred [N, >=m] ranked ids, actual [N, k] ids, resident bool [E], size int64 [E] bytes, valid bool [N]."""
        if valid is not None:
            pred, actual = pred[valid], actual[valid]
        if pred.numel() == 0:
            return
        k = actual.size(1)
        self.n += actual.size(0) * k
        a_miss = ~resident[actual]                                         # [N, k]
        self.miss += int(a_miss.sum())
        self.miss_bytes += int((size[actual] * a_miss).sum())
        for m in M_LIST:
            if pred.size(1) < m:
                continue
            self.seen.add(m)
            p = pred[:, :m]
            in_p = (actual.unsqueeze(-1) == p.unsqueeze(1)).any(-1)        # [N, k] real expert inside the guess
            self.hit[m] += int(in_p.sum())
            cov = in_p & a_miss
            self.cov[m] += int(cov.sum())
            self.cov_bytes[m] += int((size[actual] * cov).sum())
            used = (p.unsqueeze(-1) == actual.unsqueeze(1)).any(-1)        # [N, m] guess that was used
            waste = ~resident[p] & ~used
            self.waste_bytes[m] += int((size[p] * waste).sum())

    def add_union(self, preds: list, actual: torch.Tensor, resident: torch.Tensor, size: torch.Tensor, m: int,
                  count: bool = True):
        """The union of several ranked guesses (each already cut to its width) scored as one guess of label width m;
        repeated ids count once. count=False: the real ids were already counted (another width, same tokens)."""
        N, E = actual.size(0), resident.numel()
        a_miss = ~resident[actual]
        if count:
            self.n += N * actual.size(1)
            self.miss += int(a_miss.sum())
            self.miss_bytes += int((size[actual] * a_miss).sum())
        mask = torch.zeros(N, E, dtype=torch.bool, device=actual.device)
        for p in preds:
            mask.scatter_(1, p.long(), True)
        in_p = mask.gather(1, actual)
        self.seen.add(m)
        self.hit[m] += int(in_p.sum())
        cov = in_p & a_miss
        self.cov[m] += int(cov.sum())
        self.cov_bytes[m] += int((size[actual] * cov).sum())
        act = torch.zeros(N, E, dtype=torch.bool, device=actual.device).scatter_(1, actual, True)
        waste = mask & ~resident.unsqueeze(0) & ~act
        self.waste_bytes[m] += int((waste.float() @ size.float()).sum())

    def merge(self, o: "Score"):
        self.n += o.n
        self.miss += o.miss
        self.miss_bytes += o.miss_bytes
        self.seen |= o.seen
        for m in M_LIST:
            self.hit[m] += o.hit[m]
            self.cov[m] += o.cov[m]
            self.cov_bytes[m] += o.cov_bytes[m]
            self.waste_bytes[m] += o.waste_bytes[m]

    def report(self, tokens: int, k: int) -> dict:
        out = {"recall": {}, "miss_coverage": {}, "covered_mb_per_token": {}, "wasted_mb_per_token": {}}
        for m in M_LIST:
            if not self.n or m not in self.seen:
                continue
            out["recall"][m] = round(self.hit[m] / self.n, 4)
            out["miss_coverage"][m] = round(self.cov[m] / max(1, self.miss), 4)
            out["covered_mb_per_token"][m] = round(self.cov_bytes[m] / max(1, tokens) / 1e6, 2)
            out["wasted_mb_per_token"][m] = round(self.waste_bytes[m] / max(1, tokens) / 1e6, 2)
        out["miss_rate"] = round(self.miss / max(1, self.n), 4)
        out["miss_mb_per_token"] = round(self.miss_bytes / max(1, tokens) / 1e6, 2)
        return out


def prev_position(actual: torch.Tensor, offsets: list) -> tuple[torch.Tensor, torch.Tensor]:
    """The previous position's ids at the same layer (row t-1), and a mask that drops each sequence's first token."""
    prev = torch.roll(actual, 1, dims=0)
    valid = torch.ones(actual.size(0), dtype=torch.bool, device=actual.device)
    valid[torch.tensor(offsets[:-1], device=actual.device)] = False
    return prev, valid


# -- the run -------------------------------------------------------------------------------------------------------
@torch.inference_mode()
def early_guesses(s, blk, gate, score_func: str, temp: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Two ranked guesses [N, M_MAX] of layer `blk`'s experts made before its attention, from the current streams
    (after the engram injection, as the served layer has them):
      skip: its MoE input rebuilt with the attention output set to zero (phase_a of dsv41q.stream without blk.attn)
      ain:  its router on its attention input (attn_norm(hc_pre(h, pre_mix)), what a hook on the attention sees)"""
    sk, ai = [], []
    for st in s.states:
        h = st.h
        if blk.engram is not None:
            h = blk.engram(h, st.hashes[:, :, blk.engram.layer_hash_index, :], None)
        attn_pre, attn_post, attn_comb = blk.hc_mixes(h, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)
        xa = blk.attn_norm(blk.hc_pre(h, st.pre_mix))
        ai.append(ranked(gate_scores(xa.view(-1, xa.size(-1)), *gate, score_func, temp)).to(torch.int16))
        zero = torch.zeros(h.size(0), h.size(1), h.size(-1), dtype=h.dtype, device=h.device)
        x = blk.hc_post(zero, h, attn_post, attn_comb)
        x = blk.ffn_norm(blk.hc_pre(x, attn_pre))
        sk.append(ranked(gate_scores(x.view(-1, x.size(-1)), *gate, score_func, temp)).to(torch.int16))
    return torch.cat(sk), torch.cat(ai)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("panel")
    ap.add_argument("index")
    ap.add_argument("out")
    ap.add_argument("--exl3-ckpt", default="", help="the served EXL3 pack (routed experts + dense), as p4_kld.py")
    ap.add_argument("--prior", required=True)
    ap.add_argument("--plan", required=True, help="exl3_moe_plan.json of the served build (expert K sizes)")
    ap.add_argument("--pool-gib", type=float, default=80.0)
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--max-layers", type=int, default=0, help="debug: only the first N layers")
    ap.add_argument("--save-x", type=int, default=0, help="save this many fixed token rows of each layer's MoE input")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from dsv41q.exl3 import quant_moe
    from dsv41q.overlay import Exl3Checkpoint, overlay_block
    from dsv41q.stream import Streamer

    d = load_file(a.panel)
    toks, offs = d["tokens"].tolist(), d["offsets"].tolist()
    n = len(offs) - 1 if not a.max_seqs else min(a.max_seqs, len(offs) - 1)
    seqs = [toks[offs[i]: offs[i + 1]] for i in range(n)]
    lens = [len(q) for q in seqs]
    seq_offs = [0]
    for L in lens:
        seq_offs.append(seq_offs[-1] + L)
    N = seq_offs[-1]
    torch.set_default_dtype(torch.bfloat16)
    t0 = time.time()
    s = Streamer(a.model, seqs)
    dev = s.device
    args = s.args
    n_layers = a.max_layers or args.n_layers
    packs = [Exl3Checkpoint(a.exl3_ckpt)] if a.exl3_ckpt else []

    plan = json.load(open(a.plan))
    sizes = []
    for l in range(args.n_layers):
        x = plan["layers"][str(l)]
        sizes.append([int(c) * REC_BYTES_PER_K for c in x["k"]])
    prior = json.load(open(a.prior))
    res = static_resident(prior, sizes, int(a.pool_gib * 2**30))
    resident = [r.to(dev) for r in res]
    size_t = [torch.tensor(z, dtype=torch.int64, device=dev) for z in sizes]
    print(f"static cache {a.pool_gib} GiB (share per byte): {sum(int(r.sum()) for r in res)} of "
          f"{sum(len(z) for z in sizes)} experts",
          flush=True)

    gates = []                                          # every layer's router, fp32 on the device (~0.3 GB)
    for l in range(args.n_layers):
        w = s.ckpt.get(f"layers.{l}.ffn.gate.weight", dev).float()
        b = s.ckpt.get(f"layers.{l}.ffn.gate.bias", dev).float()
        gates.append((w, b))
    sf, temp = args.score_func, float(getattr(args, "gate_temp", 1.0))
    prior_rank = [ranked(torch.tensor(p, device=dev).unsqueeze(0), M_MAX)[0] for p in prior]

    gx = torch.Generator().manual_seed(0)
    x_rows = torch.randperm(N, generator=gx, device="cpu")[: a.save_x].sort()[0].to(dev) if a.save_x else None
    if a.save_x:
        os.makedirs(os.path.join(a.out, "x_samples"), exist_ok=True)

    names = ("cur1", "cur2", "skip", "ain", "prev", "prior")
    unions = {"cur1+skip": ("cur1", "skip"), "cur1+ain": ("cur1", "ain")}      # each cut to m/2, scored at m
    per_layer = {nm: {} for nm in tuple(names) + tuple(unions)}
    total = {nm: Score() for nm in tuple(names) + tuple(unions)}
    pending = {}                                        # (name, target layer) -> [N, M_MAX] int16 guesses
    routing = torch.zeros(N, n_layers, args.n_activated_experts, dtype=torch.int16)

    for l in range(n_layers):
        t1 = time.time()
        exl3_experts = any(pk.has_experts(l) for pk in packs)
        blk = s.load(l, experts=not exl3_experts)
        moe = None
        if packs:
            tensors = {}
            for pk in packs:
                tensors.update(pk.tensors(f"layers.{l}."))
            if any(".experts." in k for k in tensors):
                moe = quant_moe(l, tensors, args.swiglu_limit)
            overlay_block(blk, l, tensors)

        if l > 0:                                       # skip: before layer l runs, from layer l-1's output streams
            pending[("skip", l)], pending[("ain", l)] = early_guesses(s, blk, gates[l], sf, temp)

        caps, xsave = [], []
        state = {"off": 0}
        orig = blk.ffn.gate.forward

        def hooked(x, image_mask=None, _orig=orig):
            w, idx = _orig(x, image_mask)
            caps.append(idx)
            o = state["off"]
            for tgt, nm in ((l + 1, "cur1"), (l + 2, "cur2")):
                if tgt < n_layers:
                    pending.setdefault((nm, tgt), []).append(
                        ranked(gate_scores(x, *gates[tgt], sf, temp)).to(torch.int16))
            if x_rows is not None:
                sel = x_rows[(x_rows >= o) & (x_rows < o + x.size(0))] - o
                xsave.append(x[sel].to(torch.bfloat16).cpu())
            state["off"] = o + x.size(0)
            return w, idx

        blk.ffn.gate.forward = hooked
        s.run_layer(blk, moe=moe)
        actual = torch.cat(caps)                        # [N, k] int64, sequence order
        assert actual.size(0) == N, (actual.size(), N)
        routing[:, l] = actual.to(torch.int16).cpu()
        if x_rows is not None:
            save_file({"x": torch.cat(xsave).contiguous(), "rows": x_rows.cpu()},
                      os.path.join(a.out, "x_samples", f"layer_{l:02d}.safetensors"))

        guesses = {"prior": prior_rank[l].unsqueeze(0).expand(N, -1)}
        for nm in ("cur1", "cur2", "skip", "ain"):
            g = pending.pop((nm, l), None)
            if g is not None:
                guesses[nm] = (torch.cat(g) if isinstance(g, list) else g).long()
        prev, valid = prev_position(actual, seq_offs)
        for nm in names:
            sc = Score()
            if nm == "prev":
                sc.add(prev, actual, resident[l], size_t[l], valid)
            elif nm in guesses:
                sc.add(guesses[nm], actual, resident[l], size_t[l])
            else:
                continue
            per_layer[nm][l] = sc.report(N, actual.size(1))
            total[nm].merge(sc)
        for un, (pa, pb) in unions.items():
            if pa in guesses and pb in guesses:
                sc = Score()
                for m in (12, 16, 24):
                    sc.add_union([guesses[pa][:, : m // 2], guesses[pb][:, : m // 2]], actual, resident[l], size_t[l],
                                 m, count=m == 12)
                per_layer[un][l] = sc.report(N, actual.size(1))
                total[un].merge(sc)
        line = " ".join(f"{nm} {per_layer[nm][l]['miss_coverage'].get(12, per_layer[nm][l]['recall'].get(6, 0)):.3f}"
                        for nm in names if l in per_layer[nm])
        print(f"layer {l:2d} {'EXL3' if moe else 'native'} miss {per_layer['prior'][l]['miss_rate']:.3f} | "
              f"coverage@12 (prev: recall@6) {line} | {time.time() - t1:.0f}s", flush=True)
        if l < n_layers - 1:
            del blk
            torch.cuda.empty_cache()

    save_file({"ids": routing.contiguous(), "offsets": torch.tensor(seq_offs, dtype=torch.int64)},
              os.path.join(a.out, "routing.safetensors"))
    out = {"tokens": N, "sequences": n, "layers": n_layers, "pool_gib": a.pool_gib, "plan": a.plan,
           "exl3_ckpt": a.exl3_ckpt, "panel": a.panel, "seconds": round(time.time() - t0),
           "total": {nm: total[nm].report(N, args.n_activated_experts) for nm in tuple(names) + tuple(unions)},
           "per_layer": per_layer}
    json.dump(out, open(os.path.join(a.out, "route_predict.json"), "w"), indent=1)
    for nm in tuple(names) + tuple(unions):
        r = out["total"][nm]
        print(f"TOTAL {nm:5s} recall {r['recall']} | miss coverage {r['miss_coverage']} | "
              f"wasted MB/token {r['wasted_mb_per_token']} | misses {r['miss_mb_per_token']} MB/token", flush=True)
    print("ROUTE_EXIT=0", flush=True)


if __name__ == "__main__":
    main()
