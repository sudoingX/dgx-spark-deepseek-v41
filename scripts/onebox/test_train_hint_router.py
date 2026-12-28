"""train_hint_router.py on synthetic data (CPU): the learned router beats the given one when the next layer's routing
is a fixed linear map of this layer's input away from it, and the output file has the serve's names."""
import json
import os
import sys
import tempfile

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_hint_router as th  # noqa: E402


def test_train_layer_improves_on_a_shifted_router():
    torch.manual_seed(0)
    H, E, n = 32, 16, 4096
    w_true = torch.randn(E, H)
    b = torch.zeros(E)
    x = torch.randn(n, H)
    y = th.score(x, w_true, b).topk(2, dim=-1)[1]
    w0 = w_true + 0.8 * torch.randn(E, H)                       # the "next layer's router" is a noisy version
    w, bb, r6, step = th.train_layer(x[:3000], y[:3000], x[3000:], y[3000:], w0, b.clone(), steps=400, lr=3e-2,
                                     l2=0.0, batch=512, eval_every=50)
    base = th.recall_at(th.score(x[3000:], w0, b), y[3000:], 2)
    got = th.recall_at(th.score(x[3000:], w, bb), y[3000:], 2)
    assert step > 0 and got > base + 0.05, (base, got)
    assert abs(r6 - th.recall_at(th.score(x[3000:], w, bb), y[3000:], 6)) < 1e-6


def test_main_writes_serve_names():
    torch.manual_seed(1)
    d = tempfile.mkdtemp()
    L, E, k, H, n = 3, 32, 2, 16, 64                             # E >= route_predict.M_MAX (24)
    os.makedirs(os.path.join(d, "x_samples"))
    rows = torch.arange(0, 2 * n, 2)
    for l in range(L):
        save_file({"x": torch.randn(n, H).to(torch.bfloat16), "rows": rows}, os.path.join(d, "x_samples", f"layer_{l:02d}.safetensors"))
    save_file({"ids": torch.randint(0, E, (2 * n, L, k)).to(torch.int16), "offsets": torch.tensor([0, 2 * n])},
              os.path.join(d, "routing.safetensors"))
    save_file({f"layers.{l}.ffn.gate.{t}": (torch.randn(E, H) if t == "weight" else torch.zeros(E)) for l in range(L)
               for t in ("weight", "bias")}, os.path.join(d, "gates.safetensors"))
    json.dump({"layers": {str(l): {"k": "2" * E} for l in range(L)}}, open(os.path.join(d, "plan.json"), "w"))
    json.dump([[1.0] * E for _ in range(L)], open(os.path.join(d, "prior.json"), "w"))
    out = os.path.join(d, "hint.safetensors")
    th.main([d, os.path.join(d, "gates.safetensors"), "--plan", os.path.join(d, "plan.json"), "--prior",
             os.path.join(d, "prior.json"), "--pool-gib", "0.00001", "-o", out, "--steps", "20", "--eval-every", "10"])
    t = load_file(out)
    assert sorted(t) == ["layers.1.hint.bias", "layers.1.hint.weight", "layers.2.hint.bias", "layers.2.hint.weight"]
    assert t["layers.1.hint.weight"].dtype == torch.bfloat16 and t["layers.1.hint.weight"].shape == (E, H)
    rep = json.load(open(os.path.join(d, "hint.json")))
    assert set(rep["layers"]) == {"1", "2"} and "learned" in rep["total"]
