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

Packs made before 9 December keep the layer-mixing matrices in bf16. They still serve, only slower: run
`scripts/make_pack.sh` again to rebuild the pack.

Settings in `scripts/config.sh` (override in `scripts/local.sh`): `SHAPE=long` (one conversation at 1M) or
`SHAPE=agents` (eight at 128K each), `DRAFTER=1|dflash2|0`, `TABLE_WARM=1|0` (n-gram table read into RAM at start; on
by default). `VISION=1` serves images and video; run `VISION=1 scripts/prepare.sh` once first so the video
decoder is built, or the serve takes images only. `PROMPT_MMA=1` reads prompts on tensor cores, 1.5-1.6x faster
(2,552 against 1,615 tok/s on a 16K prompt), but replies then depend on how the prompt was read: at temperature 1 a
resumed, concurrent or drafted request can differ from a fresh one.

`DRAFTER=dflash2` is opt-in: RadixArk's DFlash2 drafter on one stream, the MTP head past one stream and for tool calls.
On short prompts it is 11-12 % faster on one stream (116 / 108 tok/s at temperature 0 / 1), but slower on prose. Past
one stream it hands over to the MTP head, so four and eight streams run at the MTP head's speed.
`start.sh` fetches it from the Hub (Apache-2.0) on first use.

## Model

| | |
|---|---|
| Size | 47 GB on disk, about 25 GiB in memory |
| Experts | TFQ5, 4.5 bpw |
| Attention, DeltaNet, output head | MLX affine 4-bit, groups of 32 |
| Layer-mixing matrices of the residual-stream mixers | MLX affine 8-bit, groups of 32 |
| Mixer norms, embeddings, shared experts, routers | bf16 as released by Qwen |
| N-gram table | 8-bit, read into RAM at start |
| Drafter | the model's MTP head, bf16 as released |

## Quality

Settings: one Spark, thinking off, greedy, eight streams. Reference: RadixArk's NVFP4 experts with bf16 dense layers
on the same engine. GSM8K is measured on build `4bf37ca` with this pack, MMLU-Pro and HumanEval on an earlier build
with the layer-mixing matrices in bf16.

| Task | Qwen4Spark | NVFP4 reference |
|---|---|---|
| GSM8K (500) | 95.2 % | 96.6 % |
| MMLU-Pro (500) | 75.4 % | 75.8 % |
| HumanEval (164) | 91.5 % | 92.7 % |

Perplexity against the bf16 model: +3.7 % on wikitext, +2.0 % on code.

## Speed

Settings: build `4bf37ca` (TensorFold main `ebde15d1a` with #6737 and `patches-zig/` 0001-0042), MTP depth 2,
`TABLE_WARM=1`, `GU_SPLIT=1`, `SHARED_MOE=1`.

One conversation at the 1M window (`SHAPE=long`), 256-token replies, decode at temperature 0 / 1:

| Context | With the drafter | Plain | Reading the prompt |
|---|---|---|---|
| 128K | 86.7 / 79.7 tok/s | 50.2 / 49.2 tok/s | 1658 tok/s |
| 256K | 78.7 / 77.7 tok/s | 48.0 / 47.3 tok/s | 1456 tok/s |
| 512K | 74.4 / 68.0 tok/s | 45.0 / 43.4 tok/s | 1233 tok/s |
| 1M | 64.6 / 59.6 tok/s | 40.4 / 39.5 tok/s | 1031 tok/s |

Each message extends the conversation, so from 256K on the prompt resumes from the cache and the reading column times
only the new tokens.

Short prompts, 16 coding and chat prompts in turn, temperature 0 / 1, prompt reading included: 103.3 / 97.0 tok/s with
the drafter, 55.6 / 54.7 plain.

Eight conversations at 128K each (`SHAPE=agents`), short prompts, total tok/s at temperature 0 / 1:

| Streams | With the drafter | Plain |
|---|---|---|
| 1 | 127.7 / 101.3 | 55.9 / 55.4 |
| 4 | 180.3 / 168.4 | 130.2 / 131.5 |
| 8 | 255.2 / 222.1 | 209.0 / 185.4 |

The one-stream row times a single prompt, so it moves with that reply's length.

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
