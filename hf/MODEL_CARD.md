---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: tensorfold
tags:
- tfq
- qwen4
- tensorfold
- dgx-spark
- gb10
---

# Qwen4-35B-A3B, TFQ5 experts with 4-bit dense layers

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B mixture of experts, 3B active) packed for
TensorFold's Flash Next CUDA path, made to run on one NVIDIA DGX Spark (GB10) at the model's full 1M-token context
with its MTP drafter. The project that serves it: [ajensenwaud/qwen4spark-1dgx](https://github.com/ajensenwaud/qwen4spark-1dgx).

| | |
|---|---|
| Weights | 47 GB: 40 TFQ5 expert files, dense and drafter safetensors, an 8-bit n-gram table in 8 shards |
| Experts | TFQ5 4.5 bpw, the expert files of [aakaashj/Qwen4-35B-A3B-TFQ-Ultra](https://huggingface.co/aakaashj/Qwen4-35B-A3B-TFQ-Ultra) @ `4671d4bc` |
| Dense layers | attention, Gated DeltaNet and the output head in MLX affine 4-bit (groups of 32), made with mlx-vlm |
| Kept in bf16 | the residual-stream mixers (hyper-connections), embeddings, shared experts, routers and the MTP head, from the source @ `c06f0c19` |
| N-gram table | MLX affine 8-bit, groups of 32 |
| Vision | the tower is in the pack, but the engine build that serves this pack is text only for now |

## Quality

Served on one Spark with Qwen4Spark's engine, thinking off, greedy. Reference: RadixArk's NVFP4 experts with bf16
dense layers on the same engine.

| Task | This pack | NVFP4 reference |
|---|---|---|
| GSM8K (500) | 95.8 % | 96.6 % |
| MMLU-Pro (500) | 75.4 % | 75.8 % |
| HumanEval (164) | 91.5 % | 92.7 % |

No difference is statistically significant (paired McNemar, p 0.21 to 0.80). Against the bf16 model on 48 rows of
2,048 tokens: perplexity +3.6 % on wikitext and +2.2 % on code.

## Speed (one DGX Spark)

Greedy, 256-token replies unless stated.

| | 1M-token window | 8 x 128K windows |
|---|---|---|
| Decode at 128K context, plain / with the drafter | 40.2 / 72.3 tok/s | |
| Decode at 1M context, plain / with the drafter | 32.6 / 54.5 tok/s | |
| One stream, 16 short coding and chat prompts, plain / with the drafter | 43.3 / 91.0 tok/s | 43.4 / 142.1 tok/s (4 prompts) |
| Eight streams at once, plain / with the drafter | | 174.2 / 215.6 tok/s in total |
| Reading a prompt | about 480-560 tok/s | |

A cold 1M-token prompt takes about 35 minutes to read; follow-up turns resume from the prompt cache in seconds.

## Use

With Qwen4Spark: `scripts/prepare.sh`, then `./start.sh` with this pack in `MODEL_DIR`. The pack needs the Flash Next
35B build (TensorFold #6337 with kortexa-ai/TensorFold#1) and Qwen4Spark's patch that lets it load TFQ packs;
TensorFold releases cannot load it yet.

## Acknowledgements

The Qwen team for the model and its MTP head; aakaashj for the TFQ5 expert files; Blaizzy for mlx-vlm; Ash Hart for
TensorFold; francip for the Flash Next 35B path and its drafter. Evaluation data: GSM8K (MIT), MMLU-Pro (MIT),
HumanEval (MIT).

## Licence

Apache-2.0, as the source model.
