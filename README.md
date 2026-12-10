# NeoBERT

## Description

This repository is a fork of the original [NeoBERT](https://arxiv.org/abs/2502.19587) (a **next-generation encoder** model for English text representation, pre-trained from scratch on the RefinedWeb dataset), providing a baseline for training an Encoder-only model on NVIDIA Volta and Turing GPUs (for example, V100 16G, 2080Ti 11G or 22G, and T10 16G, as [GPU Benchmark from Lambda](https://lambda.ai/gpu-benchmarks) shows that V100 16G has a comparable performance to 3090 24G on BERT-base in FP16 AMP training) as well as AMD Radeon Instinct MI100 (known to fail in some [FlashAttention bf16 tests](https://github.com/Dao-AILab/flash-attention/issues/707#issuecomment-2194686217)). Accelerate and DeepSpeed are heavily utilized (based on the original NeoBERT configuration) for multi-GPU and resource-efficient training.

The key changes (from NeoBERT) are:

- Providing FlexAttention in addition to xformers Memory Efficient Attention (and FlashAttention), enabling more flexible bias at the same time.
- Enabling FP16 AMP instead of BF16, disabling TF32 (both introduced since Ampere).
- Using the wikibook dataset for rapid training.
- Decreasing the parameter size to the original BERT-base or smaller configurations, which is enough for SOTA domain-specific encoder-only models (e.g., [WavLM](https://arxiv.org/abs/2110.13900), [ViT-B](https://arxiv.org/abs/2010.11929), and [DNABERT](https://academic.oup.com/bioinformatics/article/37/15/2112/6128680)).
- Remove DeepSpeed Zero Stage 3 configuration since the model is further limited to 150M~, and the bandwidth is restricted compared to a modern GPU server. 

The TODOs include:
- Introducing DeepSpeed Zero CPU Offload on Stage 2.
- Introducing options to control convolutional relative position embedding, gated relative position bias, etc.
- Investigating [flex attention issue](https://github.com/pytorch/pytorch/issues/164813).

## Get started

Please fix "dataset" as [this issue](https://github.com/huggingface/datasets/issues/7693) has mentioned. 

```bash
python preprocess.py
accelerate launch --config_file conf/accelerate_deepspeed_zero2.yaml train.py model=[neobert,120M] 
```

## Features
| **Feature**       | **NeoBERT**                             |
|---------------------------|-----------------------------|
| `Activation`               | SwiGLU                      |
| `Positional embeddings`     | RoPE                        |
| `Normalization`            | Pre-RMSNorm                 |
| `Tokenizer`                | google/bert                 |
| `Context length`    | 1,024                       |
| `MLM Masking Rate`             | 20%                         |
| `Optimizer`                | AdamW                       |
| `Scheduler`                | CosineDecay                 |
| `Efficiency`               | Memory Efficient Attention -> FlexAttention |

## EEG model card

The EEG backbone family and its scaling/evaluation policy are documented in
[`MODEL_CARD.md`](MODEL_CARD.md).

## License and Citation

Model weights and code repository are licensed under the permissive MIT license. Please refer to the original NeoBERT repo for further information. 
