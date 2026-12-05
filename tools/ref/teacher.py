#!/usr/bin/env python3
"""Teacher logits for Qwen4-35B-A3B from transformers' BF16 forward, on one GB10.

The n-gram table (41 GB) never goes to the GPU: its rows are gathered from the memory-mapped shards on each call,
so the model fits in about 73 GB. Writes, for every row of the frozen set, the true-token log-probability and the
top-K log-probabilities at each position (fp32 log-softmax of the head's output).

  teacher.py rows   --src DIR --code DIR --wikitext PARQUET --out rows.npz
  teacher.py logits --src DIR --rows rows.npz --out teacher.npz [--topk 32] [--limit N]
"""
import argparse, glob, json, math, os, struct, sys, time
import numpy as np

SEQ = 2048


def make_rows(a):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    tok = Tokenizer.from_file(os.path.join(a.src, "tokenizer-compat", "tokenizer.json"))
    wiki = "\n\n".join(pq.read_table(a.wikitext).column("text").to_pylist())
    files = sorted(glob.glob(os.path.join(a.code, "zig/src/families/flashnext/*.zig")))
    code = "\n".join(open(f, encoding="utf-8").read() for f in files)
    rows, names = [], []
    for name, text, n in (("wiki", wiki, a.wiki_rows), ("code", code, a.code_rows)):
        ids = tok.encode(text).ids
        assert len(ids) >= n * SEQ, f"{name}: {len(ids)} tokens, need {n * SEQ}"
        for i in range(n):
            rows.append(ids[i * SEQ:(i + 1) * SEQ]); names.append(name)
    np.savez(a.out, ids=np.array(rows, dtype=np.int32), domain=np.array(names))
    print(f"{len(rows)} rows of {SEQ} tokens -> {a.out}")


class MappedRows:
    """Rows of the sharded n-gram table, gathered from the safetensors files without loading them."""

    def __init__(self, src):
        idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
        pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
        n = sum(1 for k in idx if k.startswith(pre))
        self.parts, self.starts = [], [0]
        for i in range(n):
            key = f"{pre}{i}.weight"
            path = os.path.join(src, idx[key])
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                meta = json.loads(f.read(hlen))[key]
            assert meta["dtype"] == "BF16"
            rows, dim = meta["shape"]
            off = 8 + hlen + meta["data_offsets"][0]
            self.parts.append(np.memmap(path, dtype=np.uint16, mode="r", offset=off, shape=(rows, dim)))
            self.starts.append(self.starts[-1] + rows)
        self.starts = np.array(self.starts)
        self.dim = self.parts[0].shape[1]

    def __call__(self, ids):
        import torch
        flat = ids.reshape(-1).cpu().numpy()
        part = np.searchsorted(self.starts, flat, side="right") - 1
        out = np.empty((flat.size, self.dim), dtype=np.uint16)
        for p in np.unique(part):
            m = part == p
            out[m] = self.parts[p][flat[m] - self.starts[p]]
        t = torch.from_numpy(out.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*ids.shape, self.dim).to(ids.device)


def load_model(src):
    import torch
    from torch import nn
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration
    from safetensors import safe_open

    # build the table as a 1-row stub, then route lookups to the mapped shards. qwen4_moe has its own copy of
    # qwen4_exp's classes, so patch the one in the model's own module.
    M = sys.modules[Qwen4MoeForConditionalGeneration.__module__]
    NGram = M.Qwen4MoeTextNGramEmbedding
    orig = NGram.__init__
    def init(self, *args, **kw):
        real = nn.Embedding
        nn.Embedding = lambda n, d, **k: real(1, d, **k)
        try:
            orig(self, *args, **kw)
        finally:
            nn.Embedding = real
    NGram.__init__ = init

    cfg = AutoConfig.from_pretrained(src)
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        model = Qwen4MoeForConditionalGeneration(cfg)
        torch.set_default_dtype(torch.float32)
    model.eval()
    sd = model.state_dict()
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    loaded, skipped = set(), []
    by_file = {}
    for k, f in idx.items():
        by_file.setdefault(f, []).append(k)
    for f, keys in sorted(by_file.items()):
        with safe_open(os.path.join(src, f), framework="pt", device="cpu") as st:
            for k in keys:
                if ".ngram_embedding.shard_" in k or k.startswith("mtp."):
                    continue
                if k not in sd:
                    skipped.append(k); continue
                t = st.get_tensor(k)
                assert sd[k].shape == t.shape, (k, sd[k].shape, t.shape)
                sd[k].copy_(t.to(sd[k].dtype))
                loaded.add(k)
    missing = [k for k in sd if k not in loaded and not k.endswith("ngram_embedding.weight")]
    print(f"loaded {len(loaded)} tensors; not in model: {skipped[:5]}; not in checkpoint: {missing[:10]}", flush=True)
    assert not skipped, skipped[:5]

    rows = MappedRows(src)
    tables = 0
    for mod in model.modules():
        if isinstance(mod, NGram):
            tables += 1
            assert mod.ngram_embedding.weight.shape[0] == 1, "the n-gram table was built full size"
            total = int(mod.ngram_heads_offsets[-1] + mod.ngram_heads_vocab_sizes[-1])
            assert total <= rows.starts[-1], (total, rows.starts[-1])
            stub = mod.ngram_embedding
            class Lookup(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = stub.weight  # the caller reads .weight.device
                def forward(self, ids):
                    return rows(ids)
            mod.ngram_embedding = Lookup()
    assert tables == 1, f"{tables} n-gram tables"
    return model, missing


def teacher(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    data = np.load(a.rows)
    ids = data["ids"][: a.limit or None]
    t0 = time.time()
    model, missing = load_model(a.src)
    print(f"model ready in {time.time() - t0:.0f} s", flush=True)
    nll = np.zeros((len(ids), SEQ - 1), dtype=np.float32)
    top_i = np.zeros((len(ids), SEQ - 1, a.topk), dtype=np.int32)
    top_v = np.zeros((len(ids), SEQ - 1, a.topk), dtype=np.float32)
    with torch.inference_mode():
        for r, row in enumerate(ids):
            x = torch.tensor(row, device="cuda").unsqueeze(0)
            logits = model(input_ids=x, use_cache=False).logits[0, :-1].float()
            lp = torch.log_softmax(logits, dim=-1)
            tgt = x[0, 1:]
            nll[r] = (-lp.gather(-1, tgt[:, None])[:, 0]).cpu().numpy()
            v, i = lp.topk(a.topk, dim=-1)
            top_v[r], top_i[r] = v.cpu().numpy(), i.cpu().numpy()
            print(f"row {r} {data['domain'][r]} ppl {math.exp(nll[r].mean()):.4f} ({time.time() - t0:.0f} s)", flush=True)
    meta = {"src": a.src, "rows": a.rows, "torch": torch.__version__,
            "transformers": __import__("transformers").__version__, "missing": missing,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
    np.savez(a.out, nll=nll, top_i=top_i, top_v=top_v, domain=data["domain"][: len(ids)], meta=json.dumps(meta))
    for d in sorted(set(data["domain"][: len(ids)])):
        m = data["domain"][: len(ids)] == d
        print(f"{d}: ppl {math.exp(nll[m].mean()):.4f} over {m.sum()} rows")
    print(json.dumps(meta))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--src", required=True); r.add_argument("--code", required=True)
    r.add_argument("--wikitext", required=True); r.add_argument("--out", required=True)
    r.add_argument("--wiki-rows", type=int, default=32); r.add_argument("--code-rows", type=int, default=16)
    t = sub.add_parser("logits")
    t.add_argument("--src", required=True); t.add_argument("--rows", required=True)
    t.add_argument("--out", required=True); t.add_argument("--topk", type=int, default=32)
    t.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    make_rows(a) if a.cmd == "rows" else teacher(a)


if __name__ == "__main__":
    main()
