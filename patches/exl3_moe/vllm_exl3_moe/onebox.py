# SPDX-License-Identifier: Apache-2.0
"""onebox: DeepSeek-V4.1-Flash's routed experts on NVMe for a single-GB10 serve (onebox/PLAN.md). The listed MoE
layers keep only their experts' sign vectors in memory; the trellis bytes stream through expert_disk's pinned pool.

VLLM_EXL3_MOE_DISK=<path of onebox.json> turns it on. Paths in the file are relative to its folder:
    {"k": 2 | "plan": "experts/plan.json", "num_layers": 40, "files": "experts/experts-L{:02d}.bin",
     "prior": "experts/prior.json",
     "pool_gib": 84, "half_life": 64, "prior_tokens": 8192, "queue_depth": 128, "chunk_kib": 1024,
     "host_alloc": true, "spin_ms": 1000, "max_ids": 65536}
"k": every expert at one K; "plan": an exl3_moe_plan (per-layer K strings) for a mixed-K build.
prior.json: [num_layers][num_experts] routing shares from the calibration routing counts (any scale per layer).
Layers at or past num_layers (the DSpark drafter's) keep their ordinary resident banks.

VLLM_EXL3_MOE_DISK_HALF_LIFE / _PRIOR_TOKENS override onebox.json's cache scoring (tokens; A/B without a repack).

Decode hint (onebox/PLAN.md speed lever 1): VLLM_ONEBOX_HINT_M=<m> makes every disk layer's MoE, right after its own
request, guess the next layer's experts by running the next layer's router on this layer's MoE input (m guesses a
token, ranked) and hand them to the reader, which reads up to VLLM_ONEBOX_HINT_MAX of the missing ones while the GPU
computes (expert_disk.cpp, "Decode hint"). Only batches of at most VLLM_ONEBOX_HINT_ROWS tokens hint (decode and DSpark
verify steps; prompt chunks have the prompt prefetch), and only into layers >= VLLM_ONEBOX_HINT_FROM (default 3: on the
r001 routing study, data/onebox_route/, guesses into layers 1-2 read more unused bytes than they cover). 0 (the default)
= off. VLLM_ONEBOX_HINT_ROUTER=<safetensors> (or "hint_router" in onebox.json, relative to its folder): learned routers
for the guess, layers.<l>.hint.{weight,bias} (scripts/onebox/train_hint_router.py); a layer it lacks uses its own router."""
from __future__ import annotations

import json
import logging
import os
import time

import torch

from . import expert_disk as ED

logger = logging.getLogger(__name__)

_CFG: dict | None = None
_DISK = None
_READY = False
HINT_M = int(os.environ.get("VLLM_ONEBOX_HINT_M", "0"))
HINT_MAX = int(os.environ.get("VLLM_ONEBOX_HINT_MAX", "16"))
HINT_ROWS = int(os.environ.get("VLLM_ONEBOX_HINT_ROWS", "16"))
HINT_FROM = int(os.environ.get("VLLM_ONEBOX_HINT_FROM", "3"))
_MOE: dict[int, torch.nn.Module] = {}
_GATE: dict[int, tuple | None] = {}


def config() -> dict:
    global _CFG
    if _CFG is None:
        p = os.environ.get("VLLM_EXL3_MOE_DISK", "")
        _CFG = {}
        if p:
            with open(p) as f:
                _CFG = json.load(f)
            _CFG["_dir"] = os.path.dirname(os.path.abspath(p))
    return _CFG


def enabled() -> bool:
    return bool(config())


def disk_layer(layer_idx: int) -> int | None:
    c = config()
    return layer_idx if c and 0 <= layer_idx < int(c["num_layers"]) else None


_KB: list[list[int]] | None = None


def kbits() -> list[list[int]]:
    """[num_layers][num_experts] K of every disk layer's experts."""
    global _KB
    if _KB is None:
        c = config()
        n = int(c["num_layers"])
        if c.get("plan"):
            with open(os.path.join(c["_dir"], c["plan"])) as f:
                pl = json.load(f)["layers"]
            _KB = [[int(ch) for ch in pl[str(l)]["k"]] for l in range(n)]
        else:
            _KB = [[int(c["k"])] * int(c.get("num_experts", 384)) for _ in range(n)]
    return _KB


def disk(hidden: int, inter: int, num_experts: int, top_k: int):
    """The process's ExpertDisk (created on first use: pool allocated, not filled)."""
    global _DISK
    if _DISK is None:
        c = config()
        d = c["_dir"]
        n = int(c["num_layers"])
        files = [os.path.join(d, c["files"].format(l)) for l in range(n)]
        prior = None
        if c.get("prior"):
            with open(os.path.join(d, c["prior"])) as f:
                prior = torch.tensor(json.load(f), dtype=torch.float64, device="cpu")   # create_weights runs under a CUDA default device
            if tuple(prior.shape) != (n, num_experts):
                raise ValueError(f"onebox prior is {tuple(prior.shape)}, want ({n}, {num_experts})")
        kb = kbits()
        if any(len(r) != num_experts for r in kb):
            raise ValueError(f"onebox: K table rows must have {num_experts} experts")
        gib = float(os.environ.get("VLLM_EXL3_MOE_DISK_POOL_GIB") or c["pool_gib"])
        prior_tokens = float(os.environ.get("VLLM_EXL3_MOE_DISK_PRIOR_TOKENS") or c.get("prior_tokens", 8192))
        half_life = float(os.environ.get("VLLM_EXL3_MOE_DISK_HALF_LIFE") or c.get("half_life", 64))
        t0 = time.time()
        _DISK = ED.open_disk(files, num_experts, hidden, inter, kb, float(gib * 2**30),
                             max_ids=int(c.get("max_ids", 65536)),
                             prior=prior,
                             prior_tokens=prior_tokens, half_life=half_life,
                             top_k=top_k,
                             queue_depth=int(c.get("queue_depth", 128)), chunk_bytes=int(c.get("chunk_kib", 1024)) << 10,
                             host_alloc=bool(c.get("host_alloc", True)), spin_ms=int(c.get("spin_ms", 1000)),
                             prefetch_min_ids=int(c.get("prefetch_min_ids", 1024)))
        _DISK.set_hint_max(HINT_MAX if HINT_M > 0 else 0)
        logger.warning("onebox: %s (%.1f GiB, of %d experts on disk), allocated in %.1f s, cache half-life %d tokens, "
                       "prior weight %d tokens%s", _DISK.mode(),
                       _DISK.pool_bytes() / 2**30, n * num_experts, time.time() - t0, half_life, prior_tokens,
                       f"; decode hint: {HINT_M} guesses a token, up to {HINT_MAX} reads, batches <= {HINT_ROWS}, "
                       f"into layers >= {HINT_FROM}"
                       if HINT_M > 0 else "")
    return _DISK


def register_moe(layer_idx: int, module: torch.nn.Module) -> None:
    """A disk layer's MoE module (its router and selection bias), so the layer before it can guess its experts."""
    _MOE[layer_idx] = module


_WMAP: dict | None = None


def _ckpt_tensor(name: str):
    """The served checkpoint's tensor `name` (or `<prefix>.name`, the shortest such key), from the onebox folder's
    safetensors index; None if it has none."""
    global _WMAP
    d = config()["_dir"]
    if _WMAP is None:
        with open(os.path.join(d, "model.safetensors.index.json")) as f:
            _WMAP = json.load(f)["weight_map"]
    keys = sorted((k for k in _WMAP if k == name or k.endswith("." + name)), key=len)
    if not keys:
        return None
    from safetensors import safe_open
    with safe_open(os.path.join(d, _WMAP[keys[0]]), "pt", device="cpu") as sf:
        return sf.get_tensor(keys[0])


_HINT_FILE: dict | None = None


def _hint_router(layer_idx: int):
    """(weight, bias) of layer_idx from the learned hint-router file, or None (no file, or no entry for the layer)."""
    global _HINT_FILE
    if _HINT_FILE is None:
        p = os.environ.get("VLLM_ONEBOX_HINT_ROUTER") or config().get("hint_router") or ""
        _HINT_FILE = {}
        if p:
            from safetensors.torch import load_file
            _HINT_FILE = load_file(p if os.path.isabs(p) else os.path.join(config()["_dir"], p), device="cpu")
            logger.warning("onebox: decode hint routers learned, from %s (%d layers)", p,
                           sum(k.endswith(".hint.weight") for k in _HINT_FILE))
    w = _HINT_FILE.get(f"layers.{layer_idx}.hint.weight")
    b = _HINT_FILE.get(f"layers.{layer_idx}.hint.bias")
    return None if w is None or b is None else (w, b)


def hint_gate(layer_idx: int):
    """(router weight [E, H], selection bias [E] fp32, score function) of a disk layer, or None: the module's own
    tensors when it carries them ([E, H] weight), else the checkpoint's layers.<l>.ffn.gate.{weight,bias}. Resolved
    once per layer at load (process_weights_after_loading), never during a graph capture."""
    if layer_idx in _GATE:
        return _GATE[layer_idx]
    m = _MOE.get(layer_idx)
    w = b = None
    src = "module"
    dev = torch.device("cuda", torch.cuda.current_device())
    lr = _hint_router(layer_idx)
    if lr is not None:
        src = "hint router file"
        w, b = lr[0].to(dev, torch.bfloat16), lr[1].to(dev, torch.float32)
    elif m is not None:
        for name in ("gate", "_gate", "router_gate"):
            g = getattr(m, name, None)
            gw = getattr(g, "weight", None) if g is not None else None
            if isinstance(gw, torch.Tensor) and gw.dim() == 2 and gw.size(0) == len(kbits()[layer_idx]):
                w = gw
                break
        b = getattr(m, "e_score_correction_bias", None)
        if b is None and w is not None:
            b = getattr(getattr(m, "gate", None), "e_score_correction_bias", None)
    if w is None:                                       # weight and bias from one source
        src = "checkpoint"
        t = _ckpt_tensor(f"layers.{layer_idx}.ffn.gate.weight")
        w = None if t is None else t.to(dev, torch.bfloat16)
        b = None
    if b is None:
        t = _ckpt_tensor(f"layers.{layer_idx}.ffn.gate.bias")
        b = None if t is None else t.to(dev, torch.float32)
    sf = getattr(m, "scoring_func", None) or "sqrtsoftplus"
    temp = float(config().get("gate_temp", 1.0))
    if w is not None and temp != 1.0 and src != "hint router file":
        w = w / temp                                    # the official Gate: f(x W^T / temp) + bias (learned ones: trained as served)
    if w is None or b is None:
        logger.warning("onebox: no router found for layer %d, the decode hint into it is off", layer_idx)
        _GATE[layer_idx] = None
    else:
        _GATE[layer_idx] = (w, b.float(), sf)
        if not any(v is not None for k, v in _GATE.items() if k != layer_idx):
            logger.warning("onebox: decode hint routers from the %s (%s, weight %s %s)", src, sf, tuple(w.shape), w.dtype)
    return _GATE[layer_idx]


def guess(gate, x: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
    """HINT_M ranked guesses a token of the gate's layer from MoE input x [m, H], rank-major (every token's best guess
    first), padded rows -1: the official Gate's selection, f(x W^T) + bias."""
    w, b, sf = gate
    s = torch.nn.functional.linear(x.to(w.dtype), w).float()
    if sf == "softmax":
        s = s.softmax(dim=-1)
    elif sf == "sigmoid":
        s = s.sigmoid()
    else:
        s = torch.nn.functional.softplus(s).sqrt()
    ids = (s + b).topk(HINT_M, dim=-1)[1]
    if pad is not None:
        ids = ids.masked_fill(pad[: ids.size(0)].view(-1, 1), -1)
    return ids.t().contiguous()


def _log_loop(every: float):
    """every `every` s with traffic: one line of the cache's counters over the interval (docker logs | grep onebox)."""
    last = ED.stats(_DISK)
    while True:
        time.sleep(every)
        cur = ED.stats(_DISK)
        d = {k: cur[k] - last[k] for k in cur}
        if d["requests"] == 0:
            continue
        last = cur
        looked = d["hits"] + d["misses"]
        served = d["bytes"] - d["prefetch_bytes"]          # read_ns times the serve path's reads only
        logger.warning(
            "onebox: %d requests, hit %.4f, %.2f misses a request, %.0f MB read on misses (%.2f GB/s, %.1f s), "
            "serve max %.1f ms, prefetched %d (%.0f MB, waited %.1f s), hints %d (read %d, used %d, dropped %d), "
            "errors %d", d["requests"],
            d["hits"] / max(1, looked), d["misses"] / d["requests"], served / 1e6, served / max(1, d["read_ns"]),
            d["read_ns"] / 1e9, cur["serve_max_ns"] / 1e6, d["prefetched"], d["prefetch_bytes"] / 1e6,
            d["prefetch_wait_ns"] / 1e9, d["hints"], d["hint_loads"], d["hint_used"], d["hint_drops"], d["errors"])


def ready():
    """Fill the pool with the highest-prior experts and start the reader (once, after the weights are loaded)."""
    global _READY
    if not _READY:
        t = _DISK.fill()
        _DISK.start(int(os.environ.get("VLLM_EXL3_MOE_DISK_CPU", config().get("reader_cpu", -1))))
        _READY = True
        logger.warning("onebox: pool filled in %.1f s, reader started", t)
        every = float(os.environ.get("VLLM_EXL3_MOE_DISK_LOG_S", config().get("log_s", 60)))
        if every > 0:
            import threading
            threading.Thread(target=_log_loop, args=(every,), daemon=True, name="onebox-stats").start()
    return _DISK


def tf_tables(D, layer: int, scales: dict, hidden: int, inter: int, ks):
    """TensorFold's prompt tables for one disk layer: the trellis pointers are the disk's live absolute tables, ks the
    layer's K per expert (an int: all at one K); scales in logical expert order."""
    from . import tf_experts as T
    E = D.table(layer, 3).numel()
    ks = [int(ks)] * E if isinstance(ks, int) else [int(k) for k in ks]
    dev = scales["w13_suh"].device
    k2 = torch.tensor([2 * k for k in ks], dtype=torch.int32, device=dev)
    s13, v13 = scales["w13_suh"], scales["w13_svh"]
    tb = torch.tensor([(hidden * inter // 256) * (3 * 2 * k) * 16 for k in ks], dtype=torch.int64)
    lo, hi = 2 * min(ks), 2 * max(ks)
    return T.Exl3RoutedExperts(
        D.table(layer, 3), D.table(layer, 4), D.table(layer, 5), k2, k2.clone(), k2.clone(),
        s13[:, 0].contiguous(), s13[:, 1].contiguous(), v13[:, 0].contiguous(), v13[:, 1].contiguous(),
        scales["w2_suh"], scales["w2_svh"], E, hidden, inter, T.CB_MUL1, (lo, hi), (lo, hi), tb, [D.pool()], True)


def stats() -> dict:
    return ED.stats(_DISK) if _DISK is not None else {}
