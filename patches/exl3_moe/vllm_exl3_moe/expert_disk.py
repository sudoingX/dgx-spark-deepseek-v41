# SPDX-License-Identifier: Apache-2.0
"""Routed experts streamed from NVMe into a pinned GPU-visible pool (onebox: DeepSeek-V4.1-Flash on one DGX Spark).
The reader, the pool and the tables are csrc/expert_disk.cpp (its header has the design); this module builds it and
holds the record layout: one packed file per MoE layer, its experts' [w1 | w3 | w2] EXL3 trellis records back to back
in expert order, record e K_e * unit bytes long (K2 at 5120 x 2304: 3 x 2,949,120 B). Experts of different K live in
separate slot classes of the one pool."""
from __future__ import annotations

import hashlib
import os

import torch

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "expert_disk.cpp")
        with open(src, "rb") as f:
            h = hashlib.md5(f.read()).hexdigest()[:10]
        _EXT = load(name=f"expert_disk_{h}", sources=[src], extra_cflags=["-O3"], extra_ldflags=["-ldl"], with_cuda=True,
                    verbose=bool(os.environ.get("EXL3_KERNEL_VERBOSE")))
    return _EXT


def proj_bytes(rows: int, cols: int, k: int) -> int:
    """Trellis bytes of one EXL3 linear: int16 [rows/16, cols/16, 16K]."""
    return (rows // 16) * (cols // 16) * 16 * k * 2


def record_layout(hidden: int, inter: int, k: int) -> tuple[int, list[int]]:
    """(record bytes, [w1, w3, w2] byte offsets in a record) of one expert at K bits."""
    a, b = proj_bytes(hidden, inter, k), proj_bytes(inter, hidden, k)
    rec = 2 * a + b
    if rec % 4096 or a % 16:
        raise ValueError(f"record of {rec} B is not a 4 KiB multiple (K{k}, {hidden} x {inter})")
    return rec, [0, a, 2 * a]


def _kbits(kbits, layers: int, num_experts: int) -> list[int]:
    if isinstance(kbits, int):
        return [kbits] * (layers * num_experts)
    flat = [int(k) for k in torch.as_tensor(kbits, device="cpu").reshape(-1).tolist()]
    if len(flat) != layers * num_experts:
        raise ValueError(f"kbits has {len(flat)} entries, want {layers} x {num_experts}")
    return flat


def class_slots(kbits, layers: int, num_experts: int, hidden: int, inter: int, pool_bytes: float,
                prior=None) -> dict[int, int]:
    """Slots per K for a pool of pool_bytes: every class first gets its largest per-layer count (a prompt request routes
    every expert of a layer), the rest goes to experts in order of routing share per byte (the static cache model
    scripts/onebox/onebox_allocate.py prices plans with)."""
    kb = _kbits(kbits, layers, num_experts)
    rec = {k: record_layout(hidden, inter, k)[0] for k in set(kb)}
    need = {k: 0 for k in rec}
    for l in range(layers):
        row = kb[l * num_experts:(l + 1) * num_experts]
        for k in rec:
            need[k] = max(need[k], row.count(k))
    n = dict(need)
    used = sum(need[k] * rec[k] for k in rec)
    if used > pool_bytes:
        raise ValueError(f"a pool of {pool_bytes / 2**30:.1f} GiB cannot hold one layer's experts per class "
                         f"({used / 2**30:.1f} GiB)")
    share = ([1.0] * len(kb) if prior is None else
             [float(v) for v in torch.as_tensor(prior, dtype=torch.float64, device="cpu").reshape(-1).tolist()])
    seen = {k: 0 for k in rec}
    for i in sorted(range(len(kb)), key=lambda i: -share[i] / rec[kb[i]]):
        k = kb[i]
        seen[k] += 1
        if seen[k] <= need[k]:
            continue                      # already paid for by the class minimum
        if used + rec[k] <= pool_bytes:
            used += rec[k]
            n[k] += 1
    return n


def open_disk(files: list[str], num_experts: int, hidden: int, inter: int, kbits, slots, *,
              max_ids: int = 65536, prior=None, prior_tokens: float = 8192.0, half_life: float = 32768.0,
              top_k: int = 6, queue_depth: int = 128, chunk_bytes: int = 1 << 20, host_alloc: bool = True,
              spin_ms: int = 1000, prefetch_min_ids: int = 1024):
    """An ExpertDisk over the packed files (not filled, reader not started).
    kbits: one K for every expert, or [layers, E] Ks. slots: a slot count (one K only), {K: slots}, or a float pool
    size in bytes (classes from class_slots). prior: [layers, E] routing shares."""
    L = len(files)
    kb = _kbits(kbits, L, num_experts)
    ks = sorted(set(kb))
    if isinstance(slots, float):
        slots = class_slots(kb, L, num_experts, hidden, inter, slots, prior)
    elif isinstance(slots, int):
        if len(ks) != 1:
            raise ValueError("a plain slot count needs every expert at one K: pass {K: slots} or a pool size")
        slots = {ks[0]: slots}
    a1, b1 = proj_bytes(hidden, inter, 1), proj_bytes(inter, hidden, 1)
    pr = [] if prior is None else [float(v) for v in torch.as_tensor(prior, dtype=torch.float64, device="cpu").reshape(-1).tolist()]
    return ext().ExpertDisk(list(files), num_experts, kb, 2 * a1 + b1, a1, ks, [int(slots.get(k, 0)) for k in ks],
                            max_ids, pr, float(prior_tokens), float(half_life), top_k, queue_depth, chunk_bytes,
                            host_alloc, spin_ms, prefetch_min_ids)


STAT_NAMES = ("requests", "ids", "hits", "misses", "bytes", "serve_ns", "serve_max_ns", "errors", "read_ns",
              "prefetched", "prefetch_wait_ns", "prefetch_bytes",   # bytes = misses + prefetch; read_ns = misses only
              "hints", "hint_loads", "hint_used", "hint_drops")      # hint_loads are part of prefetched


def stats(disk) -> dict[str, int]:
    return dict(zip(STAT_NAMES, disk.stats()))
