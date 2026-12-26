#!/usr/bin/env python3
"""loop_check.py: rerun chosen thinking-on rows with streaming, saving the full reasoning and answer text, no token cap
and no timeout. Writes <out>/<tag>_i<N>.json (finish, tokens, secs, chars, text tails, repeat stats) plus the raw text.
usage: loop_check.py --base-url URL --src rows.jsonl --ids 145,210 --out DIR --tag t1 --temperature 1.0 --top-p 1.0 [--conc 2]"""
import argparse, json, os, time, urllib.request, concurrent.futures as cf, collections


def stream(base, model, prompt, temperature, top_p):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "top_p": top_p,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": True}}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    reasoning, content, finish, tokens = [], [], None, None
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=None) as f:
        for raw in f:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                tokens = d["usage"].get("completion_tokens")
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if r: reasoning.append(r)
                if delta.get("content"): content.append(delta["content"])
                if ch.get("finish_reason"): finish = ch["finish_reason"]
    return "".join(reasoning), "".join(content), finish, tokens, round(time.time() - t0, 1)


def repeat_stats(text, n=200):
    # share of the last 20K chars covered by its single most common 200-char window, a cheap loop signal
    tail = text[-20000:]
    if len(tail) < 2 * n: return {"top_window_share": 0.0}
    c = collections.Counter(tail[i:i + n] for i in range(0, len(tail) - n, 50))
    w, k = c.most_common(1)[0]
    return {"top_window_count": k, "top_window_share": round(k * 50 / len(tail), 3), "top_window": w[:160]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True); ap.add_argument("--model", default="dsv41")
    ap.add_argument("--src", required=True); ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--top-p", type=float, default=1.0); ap.add_argument("--conc", type=int, default=2)
    a = ap.parse_args()
    want = {int(x) for x in a.ids.split(",")}
    rows = [json.loads(l) for l in open(a.src)]
    rows = [r for r in rows if r["i"] in want]
    os.makedirs(a.out, exist_ok=True)

    def one(r):
        rs, ct, fin, tok, secs = stream(a.base_url, a.model, r["prompt"], a.temperature, a.top_p)
        base = f"{a.out}/{a.tag}_i{r['i']}"
        open(base + "_reasoning.txt", "w").write(rs); open(base + "_answer.txt", "w").write(ct)
        rec = {"i": r["i"], "prompt": r["prompt"], "tag": a.tag, "temperature": a.temperature, "top_p": a.top_p,
               "finish": fin, "tokens": tok, "secs": secs, "reasoning_chars": len(rs), "answer_chars": len(ct),
               "reasoning_tail": rs[-600:], "answer_head": ct[:600], "repeat": repeat_stats(rs)}
        json.dump(rec, open(base + ".json", "w"), indent=1)
        print(f"{a.tag} i{r['i']}: finish {fin}, tokens {tok}, {secs} s, reasoning {len(rs)} chars, answer {len(ct)} chars, "
              f"top window share {rec['repeat'].get('top_window_share')}", flush=True)
        return rec

    with cf.ThreadPoolExecutor(a.conc) as ex:
        list(ex.map(one, rows))


if __name__ == "__main__":
    main()
