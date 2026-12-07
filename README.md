# Qwen4Spark: Qwen4-35B-A3B on one DGX Spark (GB10) with TensorFold

Alibaba's Qwen4-35B-A3B (35B parameters, 3B active, mixture of experts) served on a single DGX Spark from our own
TFQ pack, on TensorFold's Flash Next CUDA path with the model's built-in MTP drafter.

Key settings: ~4.5 bpw experts with 4-bit dense layers, 1M context window, drafter on.

## Running it

What you need: one GB10 DGX Spark with Docker and the NVIDIA runtime, and about 210 GB of free disk to build the
pack (47 GB once built; the intermediate copies can go afterwards).

Port: 8888 (API).

Commands:
```bash
scripts/prepare.sh        # the image, then TensorFold (Flash Next 35B with MTP) + patches-zig/ compiled in it
scripts/make_pack.sh      # the pack, from Qwen's weights and the TFQ5 experts of the Ultra pack (pinned, verified)
./start.sh                # OpenAI API on :8888, model id Qwen4-35B-A3B
./stop.sh
```

Settings in `scripts/config.sh` (override in `scripts/local.sh`): `SHAPE=long` (one conversation at 1M) or
`SHAPE=agents` (eight at 128K each), `DRAFTER=1|dflash2|0`, `TABLE_WARM=1|0` (n-gram table read into RAM at start; on
by default).

`DRAFTER=dflash2` is opt-in: RadixArk's DFlash2 drafter on one stream, the MTP head past one stream and for tool calls.
It is 15 % faster on one stream and within 1-3 % of the MTP head at four and eight, but slower on prose.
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
on the same engine. GSM8K is measured on build `180db2c`, MMLU-Pro and HumanEval on an earlier build.

| Task | Qwen4Spark | NVFP4 reference |
|---|---|---|
| GSM8K (500) | 96.0 % | 96.6 % |
| MMLU-Pro (500) | 75.4 % | 75.8 % |
| HumanEval (164) | 91.5 % | 92.7 % |

No difference is statistically significant. Perplexity against the bf16 model: +3.6 % on wikitext, +2.2 % on code.

## Speed

Settings: build `180db2c` (TensorFold `239f1cc` with `patches-zig/` 0001-0003), MTP depth 2, `TABLE_WARM=1`.

One conversation at the 1M window (`SHAPE=long`), 256-token replies, decode at temperature 0 / 1:

| Context | With the drafter | Plain | Reading the prompt |
|---|---|---|---|
| 128K | 76.4 / 76.2 tok/s | 43.9 / 44.0 tok/s | 548 tok/s |
| 256K | 75.5 / 70.4 tok/s | 43.1 / 42.2 tok/s | 526 tok/s |
| 512K | 68.5 / 63.6 tok/s | 40.0 / 38.8 tok/s | 502 tok/s |
| 1M | 56.1 / 53.7 tok/s | 35.9 / 31.9 tok/s | 472 tok/s |

Short prompts, 16 coding and chat prompts in turn, temperature 0 / 1: 94.1 / 90.0 tok/s with the drafter, 49.6 / 48.7 plain.

Eight conversations at 128K each (`SHAPE=agents`), short prompts, total tok/s at temperature 0 / 1:

| Streams | With the drafter | Plain |
|---|---|---|
| 1 | 97.9 / 91.8 | 49.5 / 49.5 |
| 4 | 164.2 / 150.3 | 122.3 / 122.9 |
| 8 | 234.0 / 203.4 | 193.2 / 173.4 |

A cold 1M-token prompt takes about 35 minutes to read (128K: about 4 minutes); follow-up turns resume from the
prompt cache. Performance varies for cold long prompts.

## Credits and licence

Thanks to the Qwen team for Qwen4-35B-A3B and its MTP head; Ash Hart ([@ashxhart](https://x.com/ashxhart)) for
[TensorFold](https://github.com/ashhart/TensorFold); francip for the Flash Next path at the 35B shape (TensorFold
#6337) and its embedded MTP drafter ([kortexa-ai/TensorFold#1](https://github.com/kortexa-ai/TensorFold/pull/1)), the
build this recipe runs; aakaashj for the TFQ5 Ultra pack (TensorFold #6286) whose expert files the pack reuses;
Blaizzy for mlx-vlm, which makes the 4-bit layers; RadixArk for the NVFP4 pack used as the quality reference; Mia AI
Lab for the TensorFold CUDA base image. Drafter: drowzeys for the DFlash2 port to Flash Next CUDA (patch 0004 of
[drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark)),
which `patches-zig/0003` ports; RadixArk for the DFlash2 drafter (`DRAFTER=dflash2`). Evaluation data: GSM8K (MIT), MMLU-Pro (MIT), HumanEval (MIT).

Recipe code: BSD 3-Clause. `patches-zig/` keep TensorFold's Apache-2.0. The model is Apache-2.0.
