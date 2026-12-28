# SPDX-License-Identifier: Apache-2.0
"""expert_disk (onebox SSD expert cache, csrc/expert_disk.cpp): packed K2 records on disk, a pool smaller than the
experts, routed ids served on the GPU stream (eager and replayed in a CUDA graph), then exl3_smoe over the pool against
exl3_smoe over an ordinary bank holding the same experts: bit-identical outputs while experts are evicted and reloaded.

    EXPERT_DISK_TMP=/a/dir/on/nvme python3 -m pytest -q -s test_expert_disk_gpu.py
"""
import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)

from test_kernels_gpu import DEV, H, I, LIMIT, TOPK, make_bank, random_experts  # noqa: E402
from vllm_exl3_moe import expert_disk as ED  # noqa: E402
from vllm_exl3_moe.smoe import SmoeLayer  # noqa: E402

E, L, K = 16, 2, 2          # 2 layers x 16 experts at K2, a 20-slot pool: every layer switch evicts
SLOTS = 20


def record(ex) -> bytes:
    return b"".join(ex[p][0].contiguous().numpy().tobytes() for p in ("w1", "w3", "w2"))


@pytest.fixture(scope="module")
def setup():
    d = tempfile.mkdtemp(dir=os.environ.get("EXPERT_DISK_TMP"))
    layers = [random_experts([K] * E, seed=10 + l) for l in range(L)]
    files = []
    for l, exs in enumerate(layers):
        f = os.path.join(d, f"experts-L{l:02d}.bin")
        with open(f, "wb") as fh:
            for ex in exs:
                fh.write(record(ex))
        files.append(f)
    prior = torch.rand((L, E), generator=torch.Generator().manual_seed(5))
    disk = ED.open_disk(files, E, H, I, K, SLOTS, prior=prior, top_k=TOPK, queue_depth=32)
    t = disk.fill()
    disk.start()
    print(f"\n{disk.mode()}; fill {t:.3f} s")
    yield dict(disk=disk, layers=layers, files=files)
    for f in files:
        os.remove(f)
    os.rmdir(d)


def check_resident(s, l, ids):
    """every routed expert of layer l: its w1 / w3 / w2 bytes in the pool, through the live tables, equal the file's"""
    disk, pool = s["disk"], s["disk"].pool()
    rec, po = ED.record_layout(H, I, K)
    slots = disk.slots_of(l)
    for e in sorted({int(v) for v in ids.flatten().tolist() if v >= 0}):
        assert slots[e] >= 0, f"layer {l} expert {e} not resident"
        want = torch.frombuffer(bytearray(record(s["layers"][l][e])), dtype=torch.uint8)
        for k, name in enumerate(("w1", "w3", "w2")):
            off = int(disk.table(l, k)[e].item())
            n = po[1] if k < 2 else rec - po[2]
            got = pool[off:off + n].cpu()
            assert torch.equal(got, want[po[k]:po[k] + n]), f"layer {l} expert {e} {name} differs"
            assert int(disk.table(l, 3 + k)[e].item()) == pool.data_ptr() + off


def test_stream_requests_evict_and_reload(setup):
    s = setup
    st = torch.cuda.current_stream()
    g = torch.Generator().manual_seed(1)
    for step in range(12):
        l = step % L
        ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(3)]).to(DEV, torch.int32)
        if step == 4:
            ids[0, 1] = -1
        s["disk"].enqueue(l, ids, st.cuda_stream)
        st.synchronize()
        check_resident(s, l, ids.cpu())
    stt = ED.stats(s["disk"])
    print(stt)
    assert stt["misses"] > 0 and stt["errors"] == 0 and stt["requests"] == 12


def test_graph_replay_serves_new_ids(setup):
    s = setup
    disk, pool = s["disk"], s["disk"].pool()
    ids = torch.zeros((2, TOPK), dtype=torch.int64, device=DEV)
    off1 = disk.table(1, 0)
    probe = torch.arange(64, device=DEV)
    out = torch.empty((2 * TOPK, 64), dtype=torch.uint8, device=DEV)
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        ids.copy_(torch.arange(2 * TOPK, device=DEV).view(2, TOPK) % E)
        disk.enqueue(1, ids, st.cuda_stream)
        st.synchronize()
        with torch.cuda.graph(gr, stream=st):
            disk.enqueue(1, ids, st.cuda_stream)
            out.copy_(pool[off1[ids.flatten()].unsqueeze(1) + probe])
    g = torch.Generator().manual_seed(2)
    for _ in range(8):
        new = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(2)])
        ids.copy_(new.to(DEV))
        disk.enqueue(0, torch.randperm(E, generator=g)[:TOPK].to(DEV), torch.cuda.current_stream().cuda_stream)
        gr.replay()
        torch.cuda.synchronize()
        for j, e in enumerate(new.flatten().tolist()):
            want = torch.frombuffer(bytearray(record(s["layers"][1][e])[:64]), dtype=torch.uint8)
            assert torch.equal(out[j].cpu(), want), f"replay: expert {e} bytes differ"
    assert ED.stats(disk)["errors"] == 0


def test_smoe_over_pool_bit_identical(setup):
    s = setup
    disk, pool = s["disk"], s["disk"].pool()
    ref = {}
    over = {}
    for l in range(L):
        b = make_bank(s["layers"][l], [K] * E)
        b["smoe"] = SmoeLayer(b["bank"], TOPK)
        ref[l] = b
        sc = {n: b["bank"].t[n] for n in ("w13_suh", "w13_svh", "w2_suh", "w2_svh")}
        over[l] = SmoeLayer.over_pool(pool, disk.table(l, 0), disk.table(l, 1), disk.table(l, 2), sc, K, H, I, TOPK)
    ident = torch.arange(E, dtype=torch.int64, device=DEV)
    g = torch.Generator().manual_seed(3)
    st = torch.cuda.current_stream()
    for step in range(10):
        l = step % L
        m = [1, 2, 4, 6, 8][step % 5]
        x = torch.randn((m, H), generator=g).to(DEV, torch.bfloat16)
        ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)]).to(DEV, torch.int32)
        w = torch.rand((m, TOPK), generator=g).to(DEV)
        a = ref[l]["smoe"](x, ids, w, ref[l]["perm"], LIMIT)
        disk.enqueue(l, ids, st.cuda_stream)
        o = over[l](x, ids, w, ident, LIMIT)
        torch.cuda.synchronize()
        assert torch.equal(a, o), f"step {step}: pool output differs from the bank's (max {(a.float() - o.float()).abs().max()})"
    print(ED.stats(disk))


def test_tf_prompt_over_pool_bit_identical(setup):
    """the prompt path: TensorFold's grouped kernels over the disk layer's live tables == over an ordinary bank"""
    from vllm_exl3_moe import onebox, tf_prompt
    s = setup
    disk = s["disk"]
    g = torch.Generator().manual_seed(4)
    ident = torch.arange(E, dtype=torch.int64, device=DEV)
    st = torch.cuda.current_stream()
    for step, m in enumerate([64, 200, 777]):
        l = step % L
        b = make_bank(s["layers"][l], [K] * E)
        sc = {n: b["bank"].t[n] for n in ("w13_suh", "w13_svh", "w2_suh", "w2_svh")}
        ex = onebox.tf_tables(disk, l, sc, H, I, K)
        x = torch.randn((m, H), generator=g).to(DEV, torch.bfloat16)
        ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)]).to(DEV, torch.int32)
        ids[3, 0] = -1
        w = torch.rand((m, TOPK), generator=g).to(DEV)
        a = tf_prompt.routed(x, w, ids, b["perm"], b["bank"], LIMIT, False, True)
        disk.enqueue(l, ids, st.cuda_stream)
        o = tf_prompt.routed_ex(x, w, ids, ident, ex, LIMIT)
        torch.cuda.synchronize()
        assert torch.equal(a, o), f"m={m}: prompt path over the pool differs (max {(a - o).abs().max()})"
    print(ED.stats(disk))


def test_prompt_prefetch_loads_next_layer(setup):
    """a request of >= prefetch_min_ids ids starts reading the next layer's missing experts; after it settles, the next
    layer's request misses nothing, and its experts' bytes are right"""
    s = setup
    files = s["files"] + [s["files"][0]]            # 3 layers: the third reuses layer 0's file (any bytes will do)
    layers = s["layers"] + [s["layers"][0]]
    disk = ED.open_disk(files, E, H, I, K, 2 * E + 4, top_k=TOPK, queue_depth=32, prefetch_min_ids=32)
    disk.fill()
    disk.start()
    base = ED.stats(disk)                           # fill()'s reads count in bytes too
    st = torch.cuda.current_stream()
    every = torch.arange(E, device=DEV, dtype=torch.int32).repeat(6).view(-1, TOPK)     # 96 ids: a "prompt chunk"
    for l in range(3):
        disk.enqueue(l, every, st.cuda_stream)
        st.synchronize()
        disk.settle()
        before = ED.stats(disk)
        if l + 1 < 3:
            nxt = disk.slots_of(l + 1)
            assert (nxt >= 0).all(), f"layer {l + 1} not prefetched: {nxt.tolist()}"
            disk.enqueue(l + 1, every, st.cuda_stream)
            st.synchronize()
            assert ED.stats(disk)["misses"] == before["misses"], "next layer's request missed after a prefetch"
            check_resident(dict(s, disk=disk, layers=layers), l + 1, every.cpu())
    stt = ED.stats(disk)
    print(disk.mode(), stt)
    assert stt["prefetched"] > 0 and stt["errors"] == 0
    rec = ED.record_layout(H, I, K)[0]
    assert stt["prefetch_bytes"] == stt["prefetched"] * rec
    assert stt["bytes"] - base["bytes"] == (stt["misses"] - base["misses"] + stt["prefetched"]) * rec


def _hint_disk(s, slots):
    disk = ED.open_disk(s["files"], E, H, I, K, slots, top_k=TOPK, queue_depth=32, prefetch_min_ids=0)
    disk.fill()
    disk.start()
    return disk


def test_hint_reads_guessed_experts_before_the_request(setup):
    """a decode hint for layer 1 put on the stream after layer 0's request (no wait) reads the guessed experts that are
    not resident, at most hint_max, best first, never into a slot layer 0's request uses; layer 1's request for them
    then misses nothing, hint_used counts what it routed, and the bytes in the slots are right"""
    s = setup
    disk = _hint_disk(s, 2 * TOPK + 4)              # 16 slots: layer 1 has 16 experts, most are cold after fill + use
    st = torch.cuda.current_stream()
    rec = ED.record_layout(H, I, K)[0]
    a = torch.arange(TOPK, device=DEV, dtype=torch.int32).view(1, -1)             # layer 0 uses experts 0..5
    disk.enqueue(0, a, st.cuda_stream)
    st.synchronize()
    cold = [e for e in range(E) if int(disk.slots_of(1)[e]) < 0]
    assert len(cold) >= 5, f"want cold layer-1 experts for the test, have {cold}"
    disk.set_hint_max(3)
    guess = torch.tensor(cold[:5], device=DEV, dtype=torch.int64)                   # ranked: the first 3 get read
    base = ED.stats(disk)
    disk.hint(1, guess, st.cuda_stream)
    st.synchronize()
    disk.settle()
    after = ED.stats(disk)
    s1 = disk.slots_of(1)
    assert all(int(s1[e]) >= 0 for e in cold[:3]), f"hinted experts not resident: {s1.tolist()}"
    assert all(int(s1[e]) < 0 for e in cold[3:5]), "hint_max ignored"
    assert all(int(disk.slots_of(0)[e]) >= 0 for e in range(TOPK)), "a hint evicted the served request's experts"
    assert after["hints"] - base["hints"] == 1 and after["hint_loads"] - base["hint_loads"] == 3
    assert after["prefetch_bytes"] - base["prefetch_bytes"] == 3 * rec
    req = torch.tensor([cold[0], cold[1]] + [int(e) for e in range(E) if int(s1[e]) >= 0 and e not in cold[:3]][:4],
                       device=DEV, dtype=torch.int32).view(1, -1)
    disk.enqueue(1, req, st.cuda_stream)
    st.synchronize()
    fin = ED.stats(disk)
    assert fin["misses"] == after["misses"], "the hinted experts missed"
    assert fin["hint_used"] - after["hint_used"] == 2                               # cold[0], cold[1] of the 3 read
    check_resident(dict(s, disk=disk), 1, req.cpu())
    assert fin["errors"] == 0


def test_hint_skips_resident_and_duplicates_and_cpu_path(setup):
    """resident and repeated ids are not read; hint_cpu does the same as the stream path; hint_max 0 turns hints off"""
    s = setup
    disk = _hint_disk(s, 2 * TOPK + 4)
    st = torch.cuda.current_stream()
    disk.enqueue(0, torch.arange(TOPK, device=DEV, dtype=torch.int32).view(1, -1), st.cuda_stream)
    st.synchronize()
    s1 = disk.slots_of(1)
    cold = [e for e in range(E) if int(s1[e]) < 0]
    warm = [e for e in range(E) if int(s1[e]) >= 0]
    disk.set_hint_max(8)
    base = ED.stats(disk)
    disk.hint_cpu(1, torch.tensor(warm[:2] + [cold[0], cold[0], cold[1]], dtype=torch.int64))
    disk.settle()
    got = ED.stats(disk)
    assert got["hint_loads"] - base["hint_loads"] == 2
    assert int(disk.slots_of(1)[cold[0]]) >= 0 and int(disk.slots_of(1)[cold[1]]) >= 0
    disk.set_hint_max(0)
    disk.hint_cpu(1, torch.tensor(cold[2:4], dtype=torch.int64))
    disk.settle()
    assert ED.stats(disk)["hint_loads"] == got["hint_loads"] and int(disk.slots_of(1)[cold[2]]) < 0


def test_hint_in_a_cuda_graph(setup):
    """request + hint captured in one graph and replayed with new ids: the hint still reads on every replay"""
    s = setup
    disk = _hint_disk(s, 2 * TOPK + 4)
    disk.set_hint_max(4)
    ids0 = torch.zeros((1, TOPK), device=DEV, dtype=torch.int32)
    hint1 = torch.zeros((4,), device=DEV, dtype=torch.int32)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):                     # warm-up outside capture
        ids0.copy_(torch.arange(TOPK, device=DEV, dtype=torch.int32).view(1, -1))
        disk.enqueue(0, ids0, side.cuda_stream)
        disk.hint(1, hint1, side.cuda_stream)
    side.synchronize()
    disk.settle()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        st = torch.cuda.current_stream()
        disk.enqueue(0, ids0, st.cuda_stream)
        disk.hint(1, hint1, st.cuda_stream)
    slots = 2 * TOPK + 4
    loaded = 0
    for rep in range(4):
        s1 = disk.slots_of(1)
        cold = [e for e in range(E) if int(s1[e]) < 0][:4]
        if not cold:
            break
        # a hint may only take slots that neither layer 0's request (experts 0..5) nor layer 1 itself holds
        avail = slots - int((s1 >= 0).sum()) - TOPK
        want = min(len(cold), max(0, avail))
        hint1.copy_(torch.tensor(cold + [cold[0]] * (4 - len(cold)), device=DEV, dtype=torch.int32))
        b = ED.stats(disk)
        g.replay()
        torch.cuda.synchronize()
        disk.settle()
        a = ED.stats(disk)
        assert a["hints"] - b["hints"] == 1 and a["errors"] == 0
        assert a["hint_loads"] - b["hint_loads"] == want, (rep, want, a, b)
        assert all(int(disk.slots_of(1)[e]) >= 0 for e in cold[:want]), f"replay {rep}: hinted experts not resident"
        assert all(int(disk.slots_of(0)[e]) >= 0 for e in range(TOPK)), "a hint evicted layer 0's served experts"
        loaded += want
    assert loaded > 0, "no replay read anything"


# ---- mixed K: per-K slot classes, variable-size records ------------------------------------------------------------

def mix_ks(l):
    return [3 if (e + l) % 3 == 0 else 2 for e in range(E)]       # 5-6 experts a layer at K3, the rest K2


@pytest.fixture(scope="module")
def mixed():
    d = tempfile.mkdtemp(dir=os.environ.get("EXPERT_DISK_TMP"))
    layers = [random_experts(mix_ks(l), seed=40 + l) for l in range(L)]
    files = []
    for l, exs in enumerate(layers):
        f = os.path.join(d, f"mixed-L{l:02d}.bin")
        with open(f, "wb") as fh:
            for ex in exs:
                fh.write(record(ex))
        files.append(f)
    kb = [mix_ks(l) for l in range(L)]
    need = {k: max(r.count(k) for r in kb) for k in (2, 3)}
    disk = ED.open_disk(files, E, H, I, kb, {2: need[2] + 2, 3: need[3] + 1}, top_k=TOPK, queue_depth=32,
                        prefetch_min_ids=1 << 30)
    disk.fill()
    disk.start()
    print(f"\n{disk.mode()}")
    yield dict(disk=disk, layers=layers, files=files, kb=kb)
    for f in files:
        os.remove(f)
    os.rmdir(d)


def check_resident_mixed(s, l, ids):
    disk, pool = s["disk"], s["disk"].pool()
    slots = disk.slots_of(l)
    for e in sorted({int(v) for v in ids.flatten().tolist() if v >= 0}):
        assert slots[e] >= 0, f"layer {l} expert {e} not resident"
        rec, po = ED.record_layout(H, I, s["kb"][l][e])
        want = torch.frombuffer(bytearray(record(s["layers"][l][e])), dtype=torch.uint8)
        assert want.numel() == rec
        for k in range(3):
            off = int(disk.table(l, k)[e].item())
            n = po[1] if k < 2 else rec - po[2]
            assert torch.equal(pool[off:off + n].cpu(), want[po[k]:po[k] + n]), f"layer {l} expert {e} part {k} differs"


def logical_scales(b):
    """the bank's sign vectors in logical expert order (what moe_method does for a mixed-K disk layer)"""
    p = b["perm"]
    return {n: b["bank"].t[n].index_select(0, p) for n in ("w13_suh", "w13_svh", "w2_suh", "w2_svh")}


def test_mixed_classes_evict_within_class(mixed):
    s = mixed
    disk = s["disk"]
    cls = disk.class_slots()
    assert len(cls) == 2 and disk.pool_bytes() == sum(n * ED.record_layout(H, I, k)[0] for k, n in zip((2, 3), cls))
    st = torch.cuda.current_stream()
    g = torch.Generator().manual_seed(6)
    for step in range(12):
        l = step % L
        ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(4)]).to(DEV, torch.int32)
        disk.enqueue(l, ids, st.cuda_stream)
        st.synchronize()
        check_resident_mixed(s, l, ids.cpu())
    every = torch.arange(E, device=DEV, dtype=torch.int32).repeat(TOPK).view(-1, TOPK)
    for l in range(L):                                  # a whole layer at once: each class must hold its share
        disk.enqueue(l, every, st.cuda_stream)
        st.synchronize()
        check_resident_mixed(s, l, every.cpu())
    stt = ED.stats(disk)
    print(stt)
    assert stt["misses"] > 0 and stt["errors"] == 0


def test_mixed_smoe_and_tf_over_pool_bit_identical(mixed):
    from vllm_exl3_moe import onebox, tf_prompt
    s = mixed
    disk, pool = s["disk"], s["disk"].pool()
    ident = torch.arange(E, dtype=torch.int64, device=DEV)
    st = torch.cuda.current_stream()
    g = torch.Generator().manual_seed(7)
    for l in range(L):
        b = make_bank(s["layers"][l], s["kb"][l])
        assert b["perm"].tolist() != list(range(E)), "a mixed bank should not be in identity order"
        ref = SmoeLayer(b["bank"], TOPK)
        sc = logical_scales(b)
        over = SmoeLayer.over_pool(pool, disk.table(l, 0), disk.table(l, 1), disk.table(l, 2), sc, s["kb"][l], H, I, TOPK)
        ex = onebox.tf_tables(disk, l, sc, H, I, s["kb"][l])
        for m in (1, 3, 6):
            x = torch.randn((m, H), generator=g).to(DEV, torch.bfloat16)
            ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)]).to(DEV, torch.int32)
            w = torch.rand((m, TOPK), generator=g).to(DEV)
            a = ref(x, ids, w, b["perm"], LIMIT)
            disk.enqueue(l, ids, st.cuda_stream)
            o = over(x, ids, w, ident, LIMIT)
            torch.cuda.synchronize()
            assert torch.equal(a, o), f"layer {l} m={m}: smoe over the mixed pool differs"
        for m in (64, 300):
            x = torch.randn((m, H), generator=g).to(DEV, torch.bfloat16)
            ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)]).to(DEV, torch.int32)
            w = torch.rand((m, TOPK), generator=g).to(DEV)
            a = tf_prompt.routed(x, w, ids, b["perm"], b["bank"], LIMIT, False, True)
            disk.enqueue(l, ids, st.cuda_stream)
            o = tf_prompt.routed_ex(x, w, ids, ident, ex, LIMIT)
            torch.cuda.synchronize()
            assert torch.equal(a, o), f"layer {l} m={m}: TensorFold prompt path over the mixed pool differs"
    assert ED.stats(disk)["errors"] == 0


def test_class_slots_minimum_and_budget():
    kb = [mix_ks(l) for l in range(L)]
    r2, r3 = ED.record_layout(H, I, 2)[0], ED.record_layout(H, I, 3)[0]
    need = {k: max(r.count(k) for r in kb) for k in (2, 3)}
    tight = need[2] * r2 + need[3] * r3
    assert ED.class_slots(kb, L, E, H, I, float(tight)) == need
    big = ED.class_slots(kb, L, E, H, I, float(tight + 3 * r3 + r2 // 2))
    assert big[2] + big[3] > need[2] + need[3] and big[2] * r2 + big[3] * r3 <= tight + 3 * r3 + r2 // 2
    with pytest.raises(ValueError):
        ED.class_slots(kb, L, E, H, I, float(tight - 1))
