#!/usr/bin/env python3
"""Compare depth_probe_rr.py runs prompt by prompt: one run a boot setting, the same prompts in each (v2.2). For each run against the first: median and pooled tok/s, the geometric mean of the per-prompt tok/s ratios
with a bootstrap 95% interval, how many prompts got faster, and whether the reply texts are identical (a cache setting
moves reads, never tokens). Only scored rows (no warm-up), matched on the prompt id.

  python3 rr_paired.py data/onebox_tune/rr_knob_base_r001.json data/onebox_tune/rr_knob_hl8k_r001.json ...
"""
import json
import math
import random
import statistics
import sys


def rows(path: str) -> dict:
    d = json.load(open(path))
    return {r["id"]: r for r in d["rows"] if r["policy"] != "warmup" and r.get("decode_tps")}


def main() -> None:
    paths = sys.argv[1:]
    if len(paths) < 2:
        raise SystemExit(__doc__)
    base = rows(paths[0])
    rng = random.Random(0)
    print(f"{'run':52} {'n':>3} {'median':>7} {'pooled':>7} {'ratio':>6} {'95% CI':>15} {'faster':>7} same text")
    for p in paths:
        cur = rows(p)
        ids = sorted(set(base) & set(cur))
        med = statistics.median(cur[i]["decode_tps"] for i in ids)
        pooled = sum(cur[i]["tokens"] - 1 for i in ids) / sum(cur[i]["decode_s"] for i in ids)
        logs = [math.log(cur[i]["decode_tps"] / base[i]["decode_tps"]) for i in ids]
        g = math.exp(statistics.mean(logs))
        boot = sorted(math.exp(statistics.mean(rng.choices(logs, k=len(logs)))) for _ in range(2000))
        faster = sum(1 for x in logs if x > 0)
        same = sum(1 for i in ids if cur[i].get("text") == base[i].get("text"))
        print(f"{p.rsplit('/', 1)[-1][:52]:52} {len(ids):3d} {med:7.2f} {pooled:7.2f} {g:6.3f} "
              f"[{boot[50]:.3f}, {boot[1949]:.3f}] {faster:3d}/{len(ids):<3d} {same}/{len(ids)}")


if __name__ == "__main__":
    main()
