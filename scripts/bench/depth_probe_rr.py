#!/usr/bin/env python3
"""DSpark depth policies on a running vLLM serve, measured on text the serve has not seen: each request is a new prompt,
and the policies take turns request by request, so cache warm-up and drift land on every policy alike. For the one-box
serve (v2.2), where an expert cache makes a repeated prompt faster on every rep and a sweep that runs
one policy after another measures the cache as much as the depth.

Prompts come in blocks of one domain, as many prompts a block as policies; block b gives its prompts to the policies
rotated by b. Before each request the policy is written to the serve's depth file, which the serve reads at the first
verify step of the next request (VLLM_DSPARK_DEPTH_FILE, patch 0010). Standard library only; run on the head node:

  python3 depth_probe_rr.py --prompts /tmp/rr_prompts.jsonl --depth-file ~/.cache/dsv41-serve/dspark_depth \
      --policies fixed:0,fixed:1,fixed:2,fixed:3,fixed:4,fixed:5 --tokens 256 --out /tmp/rr.json

--prompts: jsonl lines {"id", "domain", "prompt"}, in block order (make_rr_prompts below writes them from a panel).
Output: one row a request (policy, domain, id, tokens, decode_s, steps, accepted, ms_per_step, tokens_per_step,
decode_tps, prompt_tokens, ttft_s) and a summary by policy (median ms/step and tok/s, overall and by domain); for fixed
depths, the round-cost table VLLM_DSPARK_ROUND_MS (median ms/step by depth over every request).
"""
import argparse
import collections
import json
import os
import re
import statistics
import time
import urllib.request

COUNTERS = ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total")


def metrics(base: str) -> dict:
    """vLLM's spec-decode counters (zeros on a serve without them: steps then read 0 and only tok/s is scored)."""
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
            text = r.read().decode()
    except (OSError, ValueError):
        return {name: 0.0 for name in COUNTERS}
    out = {}
    for name in COUNTERS:
        vals = [float(m.group(1)) for m in re.finditer(r"^" + re.escape(name) + r"(?:\{[^}]*\})? ([0-9.e+]+)$",
                                                          text, re.M)]
        out[name] = sum(vals)
    return out


def stream(base: str, model: str, prompt: str, tokens: int, timeout: float = 7200) -> dict:
    """One greedy chat request, thinking off, streamed: first-token time, decode time, completion tokens."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; text = []; usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    now = time.time()
                    t_first = t_first or now
                    t_last = now
                    text.append(piece)
    n = usage.get("completion_tokens") or 0
    return {"tokens": n, "prompt_tokens": usage.get("prompt_tokens"), "ttft_s": (t_first or t0) - t0,
            "decode_s": (t_last - t_first) if t_first and t_last else 0.0, "text": "".join(text)}


def summary(rows: list, policies: list) -> dict:
    out = {}
    for pol in policies:
        rs = [r for r in rows if r["policy"] == pol and r["decode_tps"]]
        if not rs:
            continue
        doms = collections.defaultdict(list)
        for r in rs:
            doms[r["domain"]].append(r)
        med = lambda xs: statistics.median(xs) if xs else None
        out[pol] = {"n": len(rs),
                    "ms_per_step": med([r["ms_per_step"] for r in rs if r["ms_per_step"]]),
                    "tokens_per_step": med([r["tokens_per_step"] for r in rs if r["tokens_per_step"]]),
                    "decode_tps": statistics.median(r["decode_tps"] for r in rs),
                    "decode_tps_pooled": sum(r["tokens"] - 1 for r in rs) / sum(r["decode_s"] for r in rs),
                    "ttft_s": statistics.median(r["ttft_s"] for r in rs),
                    "by_domain": {d: {"n": len(v), "ms_per_step": med([x["ms_per_step"] for x in v if x["ms_per_step"]]),
                                      "decode_tps": statistics.median(x["decode_tps"] for x in v)}
                                  for d, v in sorted(doms.items())}}
    fixed = sorted((int(p.split(":")[1]), p) for p in out if p.startswith("fixed:") and out[p]["ms_per_step"])
    if fixed and [d for d, _ in fixed] == list(range(len(fixed))):
        out["round_ms"] = ",".join(f"{out[p]['ms_per_step']:.1f}" for _, p in fixed)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", required=True)
    p.add_argument("--policies", required=True, help="comma separated; a conf table is conf:<ms;ms;...> (';' inside)")
    p.add_argument("--depth-file", required=True)
    p.add_argument("--base", default="http://localhost:8000")
    p.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--warmup", default=None, help="a prompts jsonl run first under the first policy, not scored")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    policies = [x.replace(";", ",") for x in a.policies.split(",")]
    warm = [json.loads(l) for l in open(a.warmup) if l.strip()] if a.warmup else []
    prompts = warm + [json.loads(l) for l in open(a.prompts) if l.strip()]
    depth_file = os.path.expanduser(a.depth_file)
    k = len(policies)
    rows = []
    for i, pr in enumerate(prompts):
        if i < len(warm):
            pol, scored = policies[0], False
        else:
            j = i - len(warm)
            pol, scored = policies[(j % k + j // k) % k], True
        with open(depth_file, "w") as f:
            f.write(pol)
        m0 = metrics(a.base)
        r = stream(a.base, a.model, pr["prompt"], a.tokens)
        m1 = metrics(a.base)
        steps = m1[COUNTERS[0]] - m0[COUNTERS[0]]
        row = {"i": i, "policy": pol if scored else "warmup", "domain": pr.get("domain"), "id": pr.get("id"),
               "tokens": r["tokens"], "prompt_tokens": r["prompt_tokens"], "ttft_s": r["ttft_s"],
               "decode_s": r["decode_s"], "steps": steps,
               "drafted": m1[COUNTERS[1]] - m0[COUNTERS[1]], "accepted": m1[COUNTERS[2]] - m0[COUNTERS[2]],
               "tokens_per_step": (r["tokens"] - 1) / steps if steps else None,
               "ms_per_step": 1000 * r["decode_s"] / steps if steps else None,
               "decode_tps": (r["tokens"] - 1) / r["decode_s"] if r["decode_s"] else None, "text": r["text"]}
        rows.append(row)
        print(json.dumps({x: (round(v, 3) if isinstance(v, float) else v) for x, v in row.items() if x != "text"}),
              flush=True)
        with open(a.out, "w") as f:
            json.dump({"policies": policies, "rows": rows, "summary": summary(rows, policies)}, f, indent=1)
    s = summary(rows, policies)
    for pol in policies:
        if pol in s:
            v = s[pol]
            print(f"{pol[:40]:40} n {v['n']:3d}  ms/step {v['ms_per_step'] or 0:7.1f}  tok/step {v['tokens_per_step'] or 0:.2f}  "
                  f"tok/s {v['decode_tps']:5.1f} (pooled {v['decode_tps_pooled']:5.1f})  " +
                  " ".join(f"{d[:6]} {x['decode_tps']:.1f}" for d, x in v["by_domain"].items()), flush=True)
    if "round_ms" in s:
        print("VLLM_DSPARK_ROUND_MS=" + s["round_ms"], flush=True)


def make_rr_prompts(panel: str, out: str, block: int, plan: dict, skip: int = 0) -> None:
    """Blocks of `block` first-user-turn prompts a domain from a panel jsonl ({"domain", "messages"}): plan = {domain:
    blocks}; prompts are taken in panel order after `skip` of each domain, blocks interleaved round-robin by domain."""
    by = collections.defaultdict(list)
    for l in open(panel):
        r = json.loads(l)
        u = next((m["content"] for m in r["messages"] if m["role"] == "user" and isinstance(m["content"], str)), None)
        if u and len(u) < 6000:
            by[r["domain"]].append({"id": r["id"], "domain": r["domain"], "prompt": u})
    blocks = {d: [by[d][skip + b * block: skip + (b + 1) * block] for b in range(n)] for d, n in plan.items()}
    for d, bs in blocks.items():
        for b in bs:
            if len(b) < block:
                raise SystemExit(f"{d}: {len(by[d])} prompts, not enough for {plan[d]} blocks of {block}")
    order = []
    while any(blocks.values()):
        for d in plan:
            if blocks[d]:
                order.append(blocks[d].pop(0))
    with open(out, "w") as f:
        for b in order:
            for x in b:
                f.write(json.dumps(x) + "\n")


if __name__ == "__main__":
    main()
