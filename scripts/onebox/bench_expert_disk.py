# SPDX-License-Identifier: Apache-2.0
"""onebox expert_disk on GB10 without vLLM: (1) fill time of the pool, (2) a decode simulation, every step's routed
ids per layer drawn from the calibration routing shares (independent tokens: a pessimistic hit rate, real text repeats
experts), put on the stream like the serve does, (3) exl3_smoe over the pool vs over an ordinary cudaMalloc bank on
one layer of random K2 experts (the pool's read path cost), (4) with --prompt, TensorFold's prompt path (prefill,
m = 512 / 2048 / 8192 rows) over the pool vs over the bank, the same comparison for prefill.
Any big files serve as record files for (1) and (2) (contents are not read by anything): e.g. the official Engram
shards. Run in the serve image with the recipe's plugin on PYTHONPATH:

  python3 bench_expert_disk.py --files /m/model-00047-of-00048.safetensors --prior prior_1214.json --pool-gib 80 \
      --steps 200 --rows 1 [--rows 6] [--smoe]
"""
import argparse
import json
import os
import time

import torch

from vllm_exl3_moe import expert_disk as ED

H, I, E, K, TOPK, L = 5120, 2304, 384, 2, 6, 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True, help="one per layer, or one reused for every layer")
    ap.add_argument("--prior", required=True)
    ap.add_argument("--pool-gib", type=float, default=80.0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 6], help="tokens a decode step (6: DSpark verify)")
    ap.add_argument("--queue-depth", type=int, default=128)
    ap.add_argument("--chunk-kib", type=int, default=1024)
    ap.add_argument("--registered", action="store_true", help="pool in registered THP malloc memory, not cudaHostAlloc")
    ap.add_argument("--cpu", type=int, default=-1, help="pin the reader to this core")
    ap.add_argument("--smoe", action="store_true")
    ap.add_argument("--prompt", action="store_true", help="with --smoe: also TensorFold's prompt path, pool vs bank")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    files = a.files if len(a.files) == L else [a.files[0]] * L
    prior = torch.tensor(json.load(open(a.prior)), dtype=torch.float64)
    rec, _ = ED.record_layout(H, I, K)
    slots = int(a.pool_gib * 2**30 // rec)
    res = {"pool_gib": a.pool_gib, "slots": slots, "queue_depth": a.queue_depth, "chunk_kib": a.chunk_kib}
    t0 = time.time()
    disk = ED.open_disk(files, E, H, I, K, slots, prior=prior, top_k=TOPK, queue_depth=a.queue_depth,
                        chunk_bytes=a.chunk_kib << 10, host_alloc=not a.registered, prefetch_min_ids=1 << 30)
    res["alloc_s"] = round(time.time() - t0, 1)
    res["fill_s"] = round(disk.fill(), 1)
    res["fill_gbps"] = round(slots * rec / res["fill_s"] / 1e9, 2)
    disk.start(a.cpu)
    print(disk.mode(), json.dumps(res), flush=True)
    st = torch.cuda.current_stream()
    g = torch.Generator().manual_seed(0)
    p = prior / prior.sum(1, keepdim=True)
    for rows in a.rows:
        ids = torch.empty((a.steps, L, rows, TOPK), dtype=torch.int32)
        for l in range(L):
            ids[:, l] = torch.multinomial(p[l].expand(a.steps * rows, E), TOPK, replacement=False,
                                          generator=g).view(a.steps, rows, TOPK).int()
        dev = ids.to("cuda")
        for warm in (True, False):
            disk.reset_stats()
            n = min(20, a.steps) if warm else a.steps
            torch.cuda.synchronize()
            t = time.time()
            for s in range(n):
                for l in range(L):
                    disk.enqueue(l, dev[s, l], st.cuda_stream)
            torch.cuda.synchronize()
            dt = time.time() - t
        sd = ED.stats(disk)
        r = {"rows": rows, "steps": a.steps, "ms_per_step": round(1e3 * dt / a.steps, 2),
             "misses_per_step": round(sd["misses"] / a.steps, 2),
             "hit_rate": round(sd["hits"] / max(1, sd["hits"] + sd["misses"]), 4),
             "read_gbps": round(sd["bytes"] / max(1, sd["read_ns"]), 2),
             "ms_per_miss": round(sd["read_ns"] / max(1, sd["misses"]) / 1e6, 3),
             "serve_max_ms": round(sd["serve_max_ns"] / 1e6, 2), "errors": sd["errors"]}
        res[f"decode_rows{rows}"] = r
        print(json.dumps(r), flush=True)
    if a.smoe:
        res["smoe"] = bench_smoe(disk, a.prompt)
        print(json.dumps(res["smoe"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


def bench_smoe(disk, prompt=False):
    """exl3_smoe on one layer of 384 random K2 experts: an ordinary bank vs the same bytes in pool slots."""
    from vllm_exl3_moe.bank import Exl3Bank
    from vllm_exl3_moe.plan import ExpertBits, LayerPlan
    from vllm_exl3_moe.smoe import SmoeLayer
    lp = LayerPlan.build(0, [ExpertBits(float(K), float(K))] * E)
    bank = Exl3Bank(lp, H, I, 1, 0)
    t = bank.allocate("cuda")
    t["w13_trellis"].random_(-32768, 32767)
    t["w2_trellis"].random_(-32768, 32767)
    for n in ("w13_suh", "w13_svh", "w2_suh", "w2_svh"):
        t[n].copy_((torch.randint(0, 2, t[n].shape, device="cuda") * 2 - 1).half() * 0.1)
    ref = SmoeLayer(bank, TOPK)
    pool = disk.pool()
    rec, po = ED.record_layout(H, I, K)
    bl = bank.bl
    # copy every expert's trellis into slots 0..383 and point a private table set at them
    offs = torch.empty((3, E), dtype=torch.int64)
    for e in range(E):
        base = e * rec
        w13 = t["w13_trellis"].view(torch.uint8)
        w2 = t["w2_trellis"].view(torch.uint8)
        pool[base:base + po[1]].copy_(w13[2 * bl.off_w1[e]:2 * bl.off_w1[e] + po[1]])
        pool[base + po[1]:base + po[2]].copy_(w13[2 * bl.off_w3[e]:2 * bl.off_w3[e] + po[1]])
        pool[base + po[2]:base + rec].copy_(w2[2 * bl.off_w2[e]:2 * bl.off_w2[e] + (rec - po[2])])
        offs[:, e] = torch.tensor([base, base + po[1], base + po[2]])
    o = offs.cuda()
    sc = {n: t[n] for n in ("w13_suh", "w13_svh", "w2_suh", "w2_svh")}
    over = SmoeLayer.over_pool(pool, o[0].contiguous(), o[1].contiguous(), o[2].contiguous(), sc, K, H, I, TOPK)
    ident = torch.arange(E, dtype=torch.int64, device="cuda")
    perm = torch.tensor(lp.perm, dtype=torch.int64, device="cuda")
    out = {}
    for m in (1, 6):
        x = torch.randn((m, H), device="cuda", dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(E)[:TOPK] for _ in range(m)]).cuda().int()
        w = torch.rand((m, TOPK), device="cuda")
        a, b = ref(x, ids, w, perm, 10.0), over(x, ids, w, ident, 10.0)
        assert torch.equal(a, b)
        for name, f in (("bank", lambda: ref(x, ids, w, perm, 10.0)), ("pool", lambda: over(x, ids, w, ident, 10.0))):
            for _ in range(20):
                f()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(500):
                f()
            torch.cuda.synchronize()
            out[f"m{m}_{name}_us"] = round((time.time() - t0) / 500 * 1e6, 1)
    if prompt:
        out.update(bench_prompt(bank, pool, offs, sc, perm, ident))
    return out


def bench_prompt(bank, pool, offs, sc, perm, ident):
    """TensorFold's prompt path (tf_prompt.routed over the bank, routed_ex over pool pointer tables), m rows."""
    from vllm_exl3_moe import tf_experts as T
    from vllm_exl3_moe import tf_prompt
    base = pool.data_ptr()
    abs_ = [(offs[j] + base).cuda().contiguous() for j in range(3)]
    k2 = torch.full((E,), 2 * K, dtype=torch.int32, device="cuda")
    s13, v13 = sc["w13_suh"], sc["w13_svh"]
    tb = torch.full((E,), (H * I // 256) * (3 * 2 * K) * 16, dtype=torch.int64)
    ex = T.Exl3RoutedExperts(abs_[0], abs_[1], abs_[2], k2, k2.clone(), k2.clone(),
                             s13[:, 0].contiguous(), s13[:, 1].contiguous(), v13[:, 0].contiguous(), v13[:, 1].contiguous(),
                             sc["w2_suh"], sc["w2_svh"], E, H, I, T.CB_MUL1, (2 * K, 2 * K), (2 * K, 2 * K), tb, [pool], True)
    out = {}
    for m in (512, 2048, 8192):
        x = torch.randn((m, H), device="cuda", dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(E)[:TOPK] for _ in range(m)]).cuda().int()
        w = torch.rand((m, TOPK), device="cuda")
        a = tf_prompt.routed(x, w, ids, perm, bank, 10.0, False, True)
        b = tf_prompt.routed_ex(x, w, ids, ident, ex, 10.0)
        assert torch.equal(a, b), f"m={m}: prompt path over the pool differs from the bank's"
        n = 5 if m == 8192 else 20
        for name, f in (("bank", lambda: tf_prompt.routed(x, w, ids, perm, bank, 10.0, False, True)),
                        ("pool", lambda: tf_prompt.routed_ex(x, w, ids, ident, ex, 10.0))):
            for _ in range(3):
                f()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n):
                f()
            torch.cuda.synchronize()
            out[f"prompt_m{m}_{name}_ms"] = round((time.time() - t0) / n * 1e3, 2)
    return out


if __name__ == "__main__":
    main()
