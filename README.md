# Qwen4Spark: Qwen4-35B-A3B on one DGX Spark (GB10) with TensorFold

Alibaba's Qwen4-35B-A3B (35B parameters, 3B active, MoE) served on a single DGX Spark from our own
TFQ5 pack, on TensorFold's Flash Next CUDA path with Qwen4's built-in MTP drafter.

Highlights: ~4.5 bpw experts, 4-bit dense layers, 1M context window, MTP drafter on by default. DFlash2 drafter available as an option. TensorFold as the inference engine. 

## Running it

What you need: one GB10 DGX Spark with Docker and the NVIDIA runtime, and about 210 GB of free disk to build the
pack (47 GB once built).

Port: 8888 (API).

Commands:
```bash
scripts/prepare.sh        # the image, then TensorFold main with the Flash Next 35B PRs + patches-zig/, compiled in it
scripts/make_pack.sh      # the pack, from Qwen's weights and the TFQ5 experts of the Ultra pack (pinned, verified)
./start.sh                # OpenAI API on :8888, model id Qwen4-35B-A3B
./stop.sh
```

Settings in `scripts/config.sh` (override in `scripts/local.sh`): `SHAPE=long` (one conversation at 1M) or
`SHAPE=agents` (eight at 128K each), `DRAFTER=1|dflash2|0`, `TABLE_WARM=1|0` (n-gram table read into RAM at start; on
by default). `VISION=1` serves images and video; run `VISION=1 scripts/prepare.sh` once first so the video
decoder is built, or the serve takes images only.

`DRAFTER=dflash2` is opt-in: RadixArk's DFlash2 drafter on one stream, the MTP head past one stream and for tool calls.
It is 17 % faster on one stream (110 / 105 tok/s at temperature 0 / 1) and within 2 % of the MTP head at four and
eight, but slower on prose.
`start.sh` fetches it from the Hub on first use. Its repo has no licence, so it is not bundled here.

## Model

| | |
|---|---|
| Size | 47 GB on disk, about 25 GiB in memory |
| Experts | TFQ5, 4.5 bpw |
| Attention, DeltaNet, output head | MLX affine 4-bit, groups of 32 |
| Residual-stream mixers, embeddings, shared experts, routers | bf16 as released by Qwen |
| N-gram table | 8-bit, read into RAM at start |
| Drafter | the model's MTP head, bf16 as released |

## Quality

Settings: one Spark, thinking off, greedy, eight streams. Reference: RadixArk's NVFP4 experts with bf16 dense layers
on the same engine. GSM8K is measured on build `89aae9b`, MMLU-Pro and HumanEval on an earlier build.

| Task | Qwen4Spark | NVFP4 reference |
|---|---|---|
| GSM8K (500) | 96.0 % | 96.6 % |
| MMLU-Pro (500) | 75.4 % | 75.8 % |
| HumanEval (164) | 91.5 % | 92.7 % |

Perplexity against the bf16 model: +3.6 % on wikitext, +2.2 % on code.

## Speed

Settings: build `89aae9b` (TensorFold main `ebde15d1a` with #6737 and `patches-zig/` 0001-0029), MTP depth 2,
`TABLE_WARM=1`, `GU_SPLIT=1`.

One conversation at the 1M window (`SHAPE=long`), 256-token replies, decode at temperature 0 / 1:

| Context | With the drafter | Plain | Reading the prompt |
|---|---|---|---|
| 128K | 76.2 / 76.6 tok/s | 45.9 / 44.8 tok/s | 1662 tok/s |
| 256K | 75.4 / 70.0 tok/s | 43.3 / 42.7 tok/s | 1440 tok/s |
| 512K | 68.7 / 63.5 tok/s | 40.9 / 40.4 tok/s | 1230 tok/s |
| 1M | 57.2 / 54.3 tok/s | 36.2 / 34.0 tok/s | 1021 tok/s |

Short prompts, 16 coding and chat prompts in turn, temperature 0 / 1: 94.4 / 90.8 tok/s with the drafter, 49.9 / 49.3 plain.

Eight conversations at 128K each (`SHAPE=agents`), short prompts, total tok/s at temperature 0 / 1:

| Streams | With the drafter | Plain |
|---|---|---|
| 1 | 100.4 / 93.1 | 50.1 / 49.6 |
| 4 | 167.5 / 155.3 | 123.5 / 124.2 |
| 8 | 237.0 / 208.0 | 197.1 / 175.1 |

## Credits and licence

Thanks to the Qwen team for Qwen4-35B-A3B and its MTP head; Ash Hart ([@ashxhart](https://x.com/ashxhart)) for
[TensorFold](https://github.com/ashhart/TensorFold) and the Flash Next 35B integration (#6737) this recipe builds on;
philip-pentatonic for the shape-generic Flash Next code and this model's shape in it (TensorFold #6727 and #6737);
francip for the first Flash Next path at the 35B shape and its MTP drafter (TensorFold #6337), co-author of the #6544
commits in `patches-zig/` that serve and draft it; aakaashj for the TFQ5 Ultra pack (TensorFold #6286) whose expert
files the pack reuses; Blaizzy for mlx-vlm, which makes the 4-bit layers; RadixArk for the NVFP4 pack used as the
quality reference; Mia AI
Lab for the TensorFold CUDA base image. Drafter: drowzeys for the DFlash2 port to Flash Next CUDA (patch 0004 of
[drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark)),
which `patches-zig/0029` ports; RadixArk for the DFlash2 drafter (`DRAFTER=dflash2`). Evaluation data: GSM8K (MIT), MMLU-Pro (MIT), HumanEval (MIT).

Recipe code: BSD 3-Clause. `patches-zig/` keep TensorFold's Apache-2.0. The model is Apache-2.0.
