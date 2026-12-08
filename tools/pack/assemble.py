#!/usr/bin/env python3
"""Assemble a Flash Next TFQ pack for Qwen4-35B-A3B: TFQ5 routed experts plus MLX affine everything else.

The engine's TFQ path (zig/src/families/flashnext/cuda_tfq3.zig) reads routed experts from moe_L{NN}.tffp5 and
the rest from MLX safetensors. The dense layers' width is whatever --dense holds (4-bit/32 is the decode lever); the
n-gram table always comes from --ple (8-bit/32), since it is gathered from disk and costs no decode bandwidth.
The routers come from --source in BF16: the loader takes nothing else for `mlp.gate`, and mlx-vlm quantises them.
Layers named in --mlx8 come from --ple at 8-bit/32 instead (the layer-mixing matrices, results/hc-quant).

  assemble.py --source HF_DIR --dense MLX_DIR --ple MLX8_DIR --experts TFQ5_DIR --out DIR [--bf16 ...] [--mlx8 ...]
"""
import argparse, glob, json, os, shutil, struct

COPY = ["chat_template.jinja", "generation_config.json", "preprocessor_config.json", "processor_config.json",
        "video_preprocessor_config.json", "tokenizer_config.json", "tiktoken.model", "LICENSE",
        "configuration.json", "encoding_qwen4.py", "processing_qwen4.py", "tokenization_qwen4.py", "qwen4_detector.py"]
# The tokenizer and chat template the engine reads, linked to the root (TensorFold main reads them only there).
COPY_DIRS = ["tokenizer-compat"]
ROOT_LINKS = ["tokenizer.json", "chat_template.jinja"]


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def tensors(src, keep):
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    by_file = {}
    for k, fn in idx.items():
        if keep(k):
            by_file.setdefault(fn, []).append(k)
    out = []
    for fn, keys in sorted(by_file.items()):
        hdr, base = header(os.path.join(src, fn))
        for k in sorted(keys):
            a, b = hdr[k]["data_offsets"]
            out.append((k, hdr[k]["dtype"], hdr[k]["shape"], os.path.join(src, fn), base + a, b - a))
    return out


def write(path, items):
    hdr: dict = {"__metadata__": {"format": "mlx"}}
    cur = 0
    for name, dtype, shape, _, _, n in items:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cur, cur + n]}
        cur += n
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path + ".tmp", "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for _, _, _, src, off, n in items:
            with open(src, "rb") as s:
                s.seek(off)
                while n:
                    chunk = s.read(min(n, 64 << 20)); f.write(chunk); n -= len(chunk)
    os.replace(path + ".tmp", path)


def main():
    p = argparse.ArgumentParser()
    for a in ("--source", "--dense", "--ple", "--experts", "--out"):
        p.add_argument(a, required=True)
    p.add_argument("--bf16", default="", help="comma list of name parts whose quantised layers come from --source in BF16")
    p.add_argument("--mlx8", default="", help="comma list of name parts whose quantised layers come from --ple; before --bf16")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ple = lambda k: ".ngram_embedding." in k
    gate = lambda k: ".mlp.gate." in k or ".mlp.shared_expert_gate." in k
    parts = [x for x in a.bf16.split(",") if x]
    keep = lambda k: any(x in k for x in parts) and "vision" not in k
    parts8 = [x for x in a.mlx8.split(",") if x]
    hf = lambda k: "lm_head" + k[len("language_model.lm_head"):] if k.startswith("language_model.lm_head") \
        else "model.language_model." + k[len("language_model.model."):]
    dense = tensors(a.dense, lambda k: ".switch_mlp." not in k and not ple(k) and not gate(k))
    # a quantised layer named in --mlx8 takes the 8-bit copy's weight, scales and biases; one named in --bf16 (and not
    # in --mlx8) swaps them for the source's BF16 weight
    layers = {it[0][:-len(".scales")] for it in dense if it[0].endswith(".scales") and "vision" not in it[0]}
    at8 = {m for m in layers if any(x in m for x in parts8)}
    swap = {m for m in layers if keep(m + ".scales")} - at8
    dense = [it for it in dense if it[0].rsplit(".", 1)[0] not in swap | at8]
    wanted = {hf(m) + ".weight": m + ".weight" for m in swap}
    dense += [(wanted[it[0]],) + it[1:] for it in tensors(a.source, lambda k: k in wanted)]
    dense += tensors(a.ple, lambda k: k.rsplit(".", 1)[0] in at8)
    names = {it[0] for it in dense}
    assert len(dense) == len(names) and all(m + ".weight" in names for m in swap)
    assert all(f"{m}.{x}" in names for m in at8 for x in ("weight", "scales", "biases"))
    routers = tensors(a.source, lambda k: k.startswith("model.language_model.layers.") and gate(k))
    dense += [("language_model.model." + it[0][len("model.language_model."):],) + it[1:] for it in routers]
    # name order, with an 8-bit layer's weight, scales and biases together in that order (as results/hc-quant's pack)
    rank = {"weight": 0, "scales": 1, "biases": 2}
    order = lambda it: (it[0].rsplit(".", 1)[0] + ".weight", rank[it[0].rsplit(".", 1)[1]]) \
        if it[0].rsplit(".", 1)[0] in at8 else (it[0], 0)
    dense.sort(key=order)
    if at8:
        print(f"{len(at8)} layers at 8-bit/32 from {a.ple}", flush=True)
    # the engine reads a shard's scales and biases from the file that holds its weight, so a shard stays in one file
    table = tensors(a.ple, ple)
    part = lambda k: int(k.split(".shards.")[1].split(".")[0])
    # the MTP head as the source holds it (BF16, HF names; the engine aliases mtp. and reads fused BF16 experts)
    mtp = tensors(a.source, lambda k: k.startswith("mtp."))
    shards = [("dense.safetensors", dense), ("mtp.safetensors", mtp)]
    shards += [(f"ngram-{i}.safetensors", [t for t in table if part(t[0]) % 8 == i]) for i in range(8)]
    weight_map = {}
    for fn, items in shards:
        write(os.path.join(a.out, fn), items)
        weight_map.update({it[0]: fn for it in items})
        print(f"{fn}: {len(items)} tensors, {sum(it[5] for it in items) / 1e9:.2f} GB", flush=True)
    # hard links: the pack folder stays whole when it is the only thing mounted, at no extra disk (a copy across disks)
    for f in sorted(glob.glob(os.path.join(a.experts, "moe_*.tffp5")) + glob.glob(os.path.join(a.experts, "pw_v*_tables.bin"))):
        dst = os.path.join(a.out, os.path.basename(f))
        if os.path.islink(dst):
            os.remove(dst)
        if not os.path.exists(dst):
            try:
                os.link(os.path.realpath(f), dst)
            except OSError:
                shutil.copy2(f, dst)
    for f in COPY:
        src = next((os.path.join(d, f) for d in (a.dense, a.experts) if os.path.exists(os.path.join(d, f))), None)
        if src:
            shutil.copy2(src, os.path.join(a.out, f))
    for f in COPY_DIRS:
        src = next((os.path.join(d, f) for d in (a.source, a.experts) if os.path.isdir(os.path.join(d, f))), None)
        if src:
            shutil.copytree(src, os.path.join(a.out, f), dirs_exist_ok=True)
    for f in ROOT_LINKS:
        dst = os.path.join(a.out, f)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.join("tokenizer-compat", f), dst)
    total = sum(it[5] for _, items in shards for it in items)
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))},
              open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    cfg = json.load(open(os.path.join(a.dense, "config.json")))
    q = {k: v for k, v in (cfg.get("quantization") or {}).items()
         if ".ngram_embedding." not in k and not k.endswith((".mlp.gate", ".mlp.shared_expert_gate"))}
    q.update({k: v for k, v in json.load(open(os.path.join(a.ple, "config.json")))["quantization"].items()
              if ".ngram_embedding." in k})
    q.update({m: {"group_size": 32, "bits": 8} for m in sorted(at8)})
    cfg["quantization"] = cfg["quantization_config"] = q
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print(f"{a.out}: {total / 1e9:.1f} GB safetensors + TFQ5 experts", flush=True)


if __name__ == "__main__":
    main()
