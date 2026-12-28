# SPDX-License-Identifier: Apache-2.0
"""Bit allocation for the one-box serve (experts streamed from NVMe through a fixed pinned pool).

p4_allocate.py prices an expert's K by its KL cost (alpha_l * eps(K) * tshare_e / tokens_l) under an average-bpw memory
budget. On one box every expert lives on the SSD; what K costs is (a) pool space when the expert is resident and
(b) SSD bytes read per token when it is not (its routing share x its record size). Per expert, choose K and
resident/streamed to minimise
    imp_e * eps(K) + mu * resident * bytes(K) + lam * (1 - resident) * share_e * bytes(K)
mu is bisected so the resident bytes fill --pool-gib; lam (cost per MB read per token) sets the speed / quality trade,
swept with --lam a,b,c. --reuse PLAN limits K to {2, PLAN's K} (no new encodes beyond pass 1's K2 + the PLAN build).
Static model: independent tokens, cache = the plan's resident set; real text repeats experts, so the hit rate is a floor.

  python3 onebox_allocate.py data/p0_stats_1214/merged_bal --alpha data/alpha_sensitivity_1214.json \
      --eps 2:0.026,3:0.0042,4:0.00058,5:0.000096 --pool-gib 80 --lam 0,0.0005,0.001 [--reuse plan_v21.json] [-o DIR]
"""
import argparse
import json
import os

CHAR = {2.0: "2", 3.0: "3", 4.0: "4", 5.0: "5"}
REC = 3 * 5120 * 2304 / 8          # bytes per expert per bit of K (w1 + w3 + w2 trellis)


def load(a):
    eps = {float(k): float(v) for k, v in (x.split(":") for x in a.eps.split(","))}
    alpha = {int(k): v for k, v in json.load(open(a.alpha))["alpha"].items()}
    layers = sorted(int(f[6:8]) for f in os.listdir(a.stats) if f.startswith("layer_") and f.endswith(".json"))
    reuse = json.load(open(a.reuse))["layers"] if a.reuse else None
    grid = [float(k) for k in a.grid.split(",")]
    ex = []                                   # (layer, e, importance, share per token, allowed Ks)
    for l in layers:
        st = json.load(open(os.path.join(a.stats, f"layer_{l:02d}.json")))
        tok = max(st["tokens"], 1)
        for e, (ts, c) in enumerate(zip(st["tshare"], st["count"])):
            ks = grid
            if reuse is not None:
                ks = sorted({2.0, float(reuse[str(l)]["k"][e])} & set(grid) or {2.0})
            if l in a.floor:
                ks = [k for k in ks if k >= a.floor[l]] or [max(ks)]
            ex.append((l, e, alpha[l] * ts / tok, c / tok, ks))
    return eps, layers, ex


def solve(eps, ex, pool, lam):
    def pick(mu):
        out, used = [], 0.0
        for l, e, imp, s, ks in ex:
            best = None
            for k in ks:
                b = k * REC
                for r in (1, 0):
                    v = imp * eps[k] + (mu * b if r else lam * s * b / 1e6)
                    if best is None or v < best[0]:
                        best = (v, k, r)
            out.append(best[1:])
            used += best[1] * REC if best[2] else 0.0
        return out, used
    lo, hi = 0.0, 1.0
    while pick(hi)[1] > pool:
        hi *= 4
    sol = pick(hi)[0]
    for _ in range(60):
        mid = (lo + hi) / 2
        s, used = pick(mid)
        if used > pool:
            lo = mid
        else:
            hi, sol = mid, s
    return sol


def report(eps, ex, sol, pool):
    cost = sum(x[2] * eps[k] for x, (k, r) in zip(ex, sol))
    tot = sum(x[3] for x in ex)
    # the runtime cache fills by routing score, not by this plan's flags: model it as share per byte, greedy
    order = sorted(range(len(ex)), key=lambda i: -ex[i][3] / sol[i][0])
    used, hit, miss_b = 0.0, 0.0, 0.0
    for i in order:
        b = sol[i][0] * REC
        if used + b <= pool:
            used += b; hit += ex[i][3]
        else:
            miss_b += ex[i][3] * b
    hist = {}
    for k, r in sol:
        hist[CHAR[k]] = hist.get(CHAR[k], 0) + 1
    return {"predicted_cost": round(cost, 4), "bpw": round(sum(k for k, r in sol) / len(sol), 4),
            "hist": dict(sorted(hist.items())), "hit": round(hit / tot, 4), "misses_per_token": round(tot - hit, 1),
            "miss_mb_per_token": round(miss_b / 1e6, 1), "disk_gib": round(sum(k for k, r in sol) * REC / 2**30, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stats")
    ap.add_argument("--alpha", required=True)
    ap.add_argument("--eps", default="2:0.026,3:0.0042,4:0.00058,5:0.000096")
    ap.add_argument("--grid", default="2,3,4,5")
    ap.add_argument("--pool-gib", type=float, default=80.0)
    ap.add_argument("--lam", default="0,0.0005,0.001,0.002,0.005")
    ap.add_argument("--reuse", default="")
    ap.add_argument("--floor-layers", default="", help="e.g. 37,38,39:3 (v2.1's floor for the drafter's layers)")
    ap.add_argument("-o", "--out", default="")
    a = ap.parse_args()
    a.floor = {}
    if a.floor_layers:
        ls_, kf = a.floor_layers.split(":")
        a.floor = {int(l): float(kf) for l in ls_.split(",")}
    eps, layers, ex = load(a)
    pool = a.pool_gib * 2**30
    for lam in (float(x) for x in a.lam.split(",")):
        sol = solve(eps, ex, pool, lam)
        r = report(eps, ex, sol, pool)
        print(json.dumps({"lam": lam, **r}), flush=True)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            plan = {"format": "exl3_moe_plan", "version": 1, "codebook": "mul1", "num_layers": 40, "num_experts": 384,
                    "hidden_size": 5120, "moe_intermediate_size": 2304, "layers": {}}
            for l in layers:
                plan["layers"][str(l)] = {"k": "".join(CHAR[k] for (x, (k, rr)) in zip(ex, sol) if x[0] == l)}
            plan["summary"] = {"onebox": True, "lam": lam, "pool_gib": a.pool_gib, "reuse": a.reuse or None,
                               "floor_layers": a.floor_layers or None, **r}
            json.dump(plan, open(os.path.join(a.out, f"plan_onebox_lam{lam:g}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
