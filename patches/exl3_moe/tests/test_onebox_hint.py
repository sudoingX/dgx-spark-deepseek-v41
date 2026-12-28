# SPDX-License-Identifier: Apache-2.0
"""onebox decode hint, Python side (CPU): the guess is the official Gate's selection ranked rank-major with padded
rows -1, and hint_gate takes a module's router or falls back to the checkpoint's."""
import json
import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
from vllm_exl3_moe import onebox  # noqa: E402


def test_guess_is_the_gate_selection_rank_major(monkeypatch):
    monkeypatch.setattr(onebox, "HINT_M", 3)
    torch.manual_seed(1)
    x, w, b = torch.randn(4, 16), torch.randn(10, 16), torch.randn(10)
    ref = (torch.nn.functional.softplus(x @ w.T).sqrt() + b).topk(3, dim=-1)[1]     # [4, 3]
    got = onebox.guess((w, b, "sqrtsoftplus"), x)
    assert got.shape == (3, 4) and torch.equal(got, ref.t())                       # row r = every token's rank r
    pad = torch.tensor([False, False, True, True])
    got = onebox.guess((w, b, "sqrtsoftplus"), x, pad)
    assert (got[:, 2:] == -1).all() and torch.equal(got[:, :2], ref[:2].t())
    got = onebox.guess((w, b, "sigmoid"), x)
    assert torch.equal(got, ((x @ w.T).sigmoid() + b).topk(3, dim=-1)[1].t())


def test_hint_gate_module_then_checkpoint(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("hint_gate puts checkpoint tensors on the current CUDA device")
    from safetensors.torch import save_file
    d = tempfile.mkdtemp()
    t = {"layers.2.ffn.gate.weight": torch.full((8, 4), 2.0, dtype=torch.bfloat16),
         "layers.2.ffn.gate.bias": torch.arange(8, dtype=torch.float32),
         "layers.12.ffn.gate.weight": torch.zeros(8, 4, dtype=torch.bfloat16),       # decoys a loose match would take
         "layers.2.ffn.gate.bias_vl": torch.full((8,), 9.0),
         "mtp.0.layers.2.ffn.gate.bias": torch.full((8,), 7.0)}
    save_file(t, os.path.join(d, "m.safetensors"))
    json.dump({"weight_map": {k: "m.safetensors" for k in t}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    monkeypatch.setattr(onebox, "_CFG", {"_dir": d, "num_layers": 3})
    monkeypatch.setattr(onebox, "_KB", [[2] * 8] * 3)
    monkeypatch.setattr(onebox, "_WMAP", None)
    monkeypatch.setattr(onebox, "_MOE", {})
    monkeypatch.setattr(onebox, "_GATE", {})

    class G(torch.nn.Module):
        def __init__(self, e):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(e, 4))

    class M(torch.nn.Module):
        def __init__(self, e=8):
            super().__init__()
            self.gate = G(e)
            self.e_score_correction_bias = torch.nn.Parameter(torch.zeros(8))
            self.scoring_func = "sigmoid"

    onebox.register_moe(1, M())
    w, b, sf = onebox.hint_gate(1)
    assert w.shape == (8, 4) and float(w[0, 0]) == 1.0 and sf == "sigmoid" and b.dtype == torch.float32
    # layer 2: its module's "gate" is not [E, H], so the checkpoint's exact layers.2 tensors
    onebox.register_moe(2, M(e=5))
    w, b, sf = onebox.hint_gate(2)
    assert w.dtype == torch.bfloat16 and float(w[0, 0]) == 2.0 and b.tolist() == list(range(8))
    assert onebox.hint_gate(0) is None and 0 in onebox._GATE     # nothing registered, nothing in the checkpoint: off


def test_hint_router_file_wins_over_the_layer_router(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("hint_gate puts tensors on the current CUDA device")
    from safetensors.torch import save_file
    d = tempfile.mkdtemp()
    save_file({"layers.1.hint.weight": torch.full((8, 4), 3.0), "layers.1.hint.bias": torch.full((8,), 0.5)},
              os.path.join(d, "hint.safetensors"))
    monkeypatch.setattr(onebox, "_CFG", {"_dir": d, "num_layers": 3, "hint_router": "hint.safetensors"})
    monkeypatch.setattr(onebox, "_KB", [[2] * 8] * 3)
    monkeypatch.setattr(onebox, "_HINT_FILE", None)
    monkeypatch.setattr(onebox, "_MOE", {})
    monkeypatch.setattr(onebox, "_GATE", {})
    monkeypatch.delenv("VLLM_ONEBOX_HINT_ROUTER", raising=False)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(4, 8, bias=False)
            self.e_score_correction_bias = torch.nn.Parameter(torch.zeros(8))

    onebox.register_moe(1, M())
    onebox.register_moe(2, M())
    w, b, sf = onebox.hint_gate(1)
    assert float(w[0, 0]) == 3.0 and float(b[0]) == 0.5 and w.dtype == torch.bfloat16 and sf == "sqrtsoftplus"
    w2, _, _ = onebox.hint_gate(2)                   # not in the file: the layer's own router
    assert w2.shape == (8, 4) and float(w2[0, 0]) != 3.0
