# SPDX-License-Identifier: Apache-2.0
"""How far one reference checkpoint sits from another on a panel, from two p4_kld.py --mode ref files of the same panel
(ref.safetensors: per scored position the top-128 ids + logprobs and the true token's NLL). Used for an edited model
against its source (spellbreak's 1214-uncensored vs stock 1214): the edit's own movement on ordinary text, next to
our quantization's KLD against the edited model.

Exact from the files: top-1 agreement (argmax ids) and each model's mean NLL / perplexity on the true next token.
KL(a || b) is estimated on a's top-128 support plus one tail bucket (p4_kld.py's formula), with b's logprob known only
where the id is in b's own top-128. A missing id gets b's smallest stored probability (`kl_low`: b's true value there
is no higher, so this undercounts) or 1e-9 (`kl_high`: overcounts); the two bracket the true value. The p4_kld.py
number for a quantized model is exact because it has every logit.

  python3 ref_pair.py A/ref.safetensors B/ref.safetensors [--json out.json]
"""
import argparse
import json
import math

import torch
from safetensors.torch import load_file


def pair(a_path, b_path, chunk=1024):
    a, b = load_file(a_path), load_file(b_path)
    if not torch.equal(a["lens"], b["lens"]):
        raise SystemExit("the two refs are not the same panel (lens differ)")
    n = a["ids"].shape[0]
    agree, kl_lo, kl_hi = 0, 0.0, 0.0
    for o in range(0, n, chunk):
        ai, al = a["ids"][o:o + chunk].long(), a["logprobs"][o:o + chunk].double()
        bi, bl = b["ids"][o:o + chunk].long(), b["logprobs"][o:o + chunk].double()
        agree += int((ai[:, 0] == bi[:, 0]).sum())
        match = ai[:, :, None] == bi[:, None, :]                       # [m, 128 a, 128 b]
        found = match.any(-1)
        q_known = torch.where(match, bl[:, None, :], torch.full_like(match, -math.inf, dtype=torch.float64)).amax(-1)
        P = al.exp()
        p_rest = (1 - P.sum(-1)).clamp_min(1e-12)
        for floor, acc in ((bl[:, -1:].expand_as(q_known), "lo"), (torch.full_like(q_known, math.log(1e-9)), "hi")):
            lq = torch.where(found, q_known, floor)
            Q = lq.exp()
            q_rest = (1 - Q.sum(-1)).clamp_min(1e-12)
            kl = (P * (al - lq)).sum(-1) + p_rest * (p_rest.log() - q_rest.log())
            if acc == "lo":
                kl_lo += float(kl.sum())
            else:
                kl_hi += float(kl.sum())
    na, nb = a["nll"].double().mean().item(), b["nll"].double().mean().item()
    return {"positions": n, "top1_agreement": agree / n, "kl_low": kl_lo / n, "kl_high": kl_hi / n,
            "nll_a": na, "nll_b": nb, "ppl_a": math.exp(na), "ppl_b": math.exp(nb), "a": a_path, "b": b_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", default="")
    r = pair(ap.parse_args().a, ap.parse_args().b)
    print(f"{r['positions']:,} positions | top-1 agreement {r['top1_agreement']:.4f} | KL(a||b) {r['kl_low']:.5f} to "
          f"{r['kl_high']:.5f} | ppl a {r['ppl_a']:.4f}, b {r['ppl_b']:.4f}")
    if ap.parse_args().json:
        json.dump(r, open(ap.parse_args().json, "w"), indent=1)


if __name__ == "__main__":
    main()
