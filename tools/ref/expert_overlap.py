#!/usr/bin/env python3
"""How many distinct routed experts a verify window of k consecutive tokens touches, per layer, on real text.

A drafted round verifies k rows at once; on a fine-grained MoE at batch 1 the round reads every expert any row picks,
so this number sets a verify pass's weight bytes. Uses transformers' BF16 forward (teacher.py's loader) on the frozen
rows and records each MoE block's top-8 picks.

  expert_overlap.py --src DIR --rows rows.npz --out overlap.json [--limit N]
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from teacher import load_model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True); p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True); p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    import torch
    data = np.load(a.rows)
    ids, dom = data["ids"][: a.limit or None], data["domain"][: a.limit or None]
    model, _ = load_model(a.src)
    picks = {}
    for name, mod in model.named_modules():
        if type(mod).__name__ == "Qwen4MoeTextTopKRouter":
            layer = int(name.split(".layers.")[1].split(".")[0])
            def hook(m, inp, out, layer=layer):
                picks[layer] = out[2].detach().cpu().numpy()
            mod.register_forward_hook(hook)
    ks = list(range(1, 17))
    res = {}
    with torch.inference_mode():
        for r, row in enumerate(ids):
            picks.clear()
            model(input_ids=torch.tensor(row, device="cuda")[None], use_cache=False)
            for layer, sel in picks.items():  # sel: [tokens, 8]
                n = len(sel)
                for k in ks:
                    w = n // k
                    blocks = sel[: w * k].reshape(w, k * sel.shape[1])
                    distinct = np.array([len(np.unique(b)) for b in blocks])
                    res.setdefault(str(dom[r]), {}).setdefault(k, []).append(distinct.mean())
            print(f"row {r} {dom[r]} done", flush=True)
    out = {}
    for d, per_k in res.items():
        out[d] = {k: float(np.mean(v)) for k, v in per_k.items()}
    out["random_routing"] = {k: 256 * (1 - (1 - 8 / 256) ** k) for k in ks}
    json.dump(out, open(a.out, "w"), indent=1)
    print("k  " + "  ".join(f"{d:>8}" for d in out))
    for k in ks:
        print(f"{k:<3}" + "  ".join(f"{out[d][k]:8.1f}" for d in out))


if __name__ == "__main__":
    main()
