# SPDX-License-Identifier: Apache-2.0
"""Learned decode-hint routers for the one-Spark serve (v2.2). A study that did not ship:
the learned routers gained 0.3 points of recall and covered fewer misses, so the serve uses each layer's own router.

The serve guesses layer T's experts inside layer T-1's MoE by running layer T's own router on layer T-1's MoE input
("cur1" in route_predict.py: recall@6 0.70 on r001). This trains, per layer T, a router of the same shape (weight
[E, H], bias [E], same score function) on exactly that input, so the serve swaps the weights and changes nothing else:

    guess_T = topk(f(x_{T-1} W_T^T) + b_T),  W_T, b_T initialised from layer T's router, f = sqrtsoftplus

Data: route_predict.py --save-x output (x_samples/layer_XX.safetensors: the same fixed token rows of every layer's MoE
input) + routing.safetensors (every token's real top-k at every layer). Loss: softmax cross-entropy of the scores
(times a learned scale) against the k real experts (soft target 1/k each), + l2 * ||W - W0||^2 to stay near the router.
Rows are split by position (the first 1 - test of the sorted rows train, the rest test: mostly separate sequences);
early stop on the test recall. Reports per layer, test rows: cur1 (the router as is) vs learned, recall@6/8 and the
static-cache miss coverage / wasted MB at 6 (route_predict.Score, the serve's 80 GiB share-per-byte set).

  python3 train_hint_router.py ROUTE_DIR GATES.safetensors --plan plan.json --prior prior.json -o hint_router.safetensors
GATES: layers.<l>.ffn.gate.{weight,bias} of the served checkpoint (any dtype)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import route_predict as rp  # noqa: E402

REC = 3 * 5120 * 2304 // 8          # bytes per expert per bit of K


def score(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The official Gate's selection score, sqrtsoftplus(x W^T) + b, fp32."""
    return F.softplus(x @ w.t()).sqrt() + b


def recall_at(s: torch.Tensor, y: torch.Tensor, m: int) -> float:
    top = s.topk(m, dim=-1)[1]
    return float((y.unsqueeze(-1) == top.unsqueeze(1)).any(-1).float().mean())


def train_layer(x_tr, y_tr, x_te, y_te, w0, b0, *, steps: int, lr: float, l2: float, batch: int, eval_every: int,
                seed: int = 0, bias_only: bool = False):
    """One layer's router on (x, real top-k ids). Returns (w, b, test recall@6 of the best step, best step)."""
    g = torch.Generator(device=x_tr.device).manual_seed(seed)
    w = w0.clone().requires_grad_(not bias_only)
    b = b0.clone().requires_grad_(True)
    log_scale = torch.zeros((), device=x_tr.device, requires_grad=True)
    opt = torch.optim.Adam(([] if bias_only else [w]) + [b, log_scale], lr=lr)
    E = w0.size(0)
    tgt_tr = torch.zeros(y_tr.size(0), E, device=x_tr.device).scatter_(1, y_tr, 1.0 / y_tr.size(1))
    with torch.no_grad():
        best = (recall_at(score(x_te, w0, b0), y_te, 6), w0.clone(), b0.clone(), 0)
    for step in range(1, steps + 1):
        idx = torch.randint(0, x_tr.size(0), (min(batch, x_tr.size(0)),), device=x_tr.device, generator=g)
        s = score(x_tr[idx], w, b) * log_scale.exp() * 8.0
        loss = -(tgt_tr[idx] * F.log_softmax(s, dim=-1)).sum(-1).mean() + l2 * (w - w0).pow(2).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                r = recall_at(score(x_te, w, b), y_te, 6)
            if r > best[0]:
                best = (r, w.detach().clone(), b.detach().clone(), step)
    return best[1], best[2], best[0], best[3]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("route_dir")
    ap.add_argument("gates")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--pool-gib", type=float, default=80.0)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--test", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--layers", default="", help="comma list of target layers (default: 1 .. L-1)")
    ap.add_argument("--bias-only", action="store_true", help="train the bias only (384 numbers a layer)")
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    routing = load_file(os.path.join(a.route_dir, "routing.safetensors"))["ids"].long()   # [N, L, k]
    N, L, k = routing.shape
    gates = load_file(a.gates)
    plan = json.load(open(a.plan))["layers"]
    prior = json.load(open(a.prior))
    sizes = [[int(c) * REC for c in plan[str(l)]["k"]] for l in range(L)]
    resident = rp.static_resident(prior, sizes, int(a.pool_gib * 2**30))
    layers = [int(t) for t in a.layers.split(",")] if a.layers else list(range(1, L))

    out, report = {}, {"layers": {}, "args": vars(a)}
    tot = {nm: rp.Score() for nm in ("cur1", "learned")}
    xs = {}
    for T in layers:
        t0 = time.time()
        if T - 1 not in xs:
            xs[T - 1] = load_file(os.path.join(a.route_dir, "x_samples", f"layer_{T - 1:02d}.safetensors"))
        d = xs.pop(T - 1)
        x, rows = d["x"].to(dev).float(), d["rows"].long()
        y = routing[rows, T].to(dev)
        n_te = int(round(x.size(0) * a.test))
        x_tr, y_tr, x_te, y_te = x[:-n_te], y[:-n_te], x[-n_te:], y[-n_te:]
        w0 = gates[f"layers.{T}.ffn.gate.weight"].to(dev).float()
        b0 = gates[f"layers.{T}.ffn.gate.bias"].to(dev).float()
        w, b, r6, best_step = train_layer(x_tr, y_tr, x_te, y_te, w0, b0, steps=a.steps, lr=a.lr, l2=a.l2,
                                          batch=a.batch, eval_every=a.eval_every, bias_only=a.bias_only)
        res = resident[T].to(dev)
        size = torch.tensor(sizes[T], dtype=torch.int64, device=dev)
        row = {"best_step": best_step, "seconds": round(time.time() - t0, 1)}
        with torch.no_grad():
            for nm, (ww, bb) in (("cur1", (w0, b0)), ("learned", (w, b))):
                s = score(x_te, ww, bb)
                sc = rp.Score()
                sc.add(rp.ranked(s), y_te, res, size)
                tot[nm].merge(sc)
                rep = sc.report(n_te, k)
                row[nm] = {"recall6": round(recall_at(s, y_te, 6), 4), "recall8": round(recall_at(s, y_te, 8), 4),
                           "cov6": rep["miss_coverage"].get(6), "waste6_mb": rep["wasted_mb_per_token"].get(6)}
        report["layers"][T] = row
        out[f"layers.{T}.hint.weight"] = w.to(torch.bfloat16).cpu().contiguous()
        out[f"layers.{T}.hint.bias"] = b.float().cpu().contiguous()
        print(f"layer {T:2d} recall@6 cur1 {row['cur1']['recall6']:.3f} -> learned {row['learned']['recall6']:.3f} | "
              f"cov@6 {row['cur1']['cov6']} -> {row['learned']['cov6']} | waste@6 MB {row['cur1']['waste6_mb']} -> "
              f"{row['learned']['waste6_mb']} | step {best_step} | {row['seconds']}s", flush=True)
    report["total"] = {nm: tot[nm].report(n_te, k) for nm in tot}      # MB summed over layers, per test token
    for nm, r in report["total"].items():
        print(f"TOTAL {nm:8s} recall {r['recall']} | miss coverage {r['miss_coverage']} | wasted MB/token "
              f"{r['wasted_mb_per_token']}", flush=True)
    save_file(out, a.out, metadata={"format": "onebox_hint_router", "score_func": "sqrtsoftplus",
                                    "source": "train_hint_router.py"})
    json.dump(report, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
