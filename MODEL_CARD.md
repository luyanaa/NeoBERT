---
license: mit
library_name: pytorch
pipeline_tag: feature-extraction
tags:
  - eeg
  - neuroscience
  - biosignal
  - foundation-model
  - jepa
  - luna
  - masked-modeling
---

# EEGNeoBERT / LUNAEGNeoBERT

## Model summary

`EEGNeoBERT` and `LUNAEGNeoBERT` are encoder-only EEG foundation-model
architectures for scalp EEG. They combine a continuous patch stem, physical
4D electrode-time coordinates, factorised spatial/temporal attention, RMSNorm,
SwiGLU, and multi-depth JEPA pretraining.

The model family is deliberately **not** a text-model scale transplant:
EEG corpora are smaller and more heterogeneous than text corpora. The
reference anchor is **29.0M parameters** (`EEGNeoBERT`) and **30.8M**
(`LUNAEGNeoBERT`); larger variants are scaling experiments, not default
requirements.

**Status:** this repository contains architecture, data-pipeline, and training
code. It does **not** contain a public pretrained checkpoint. This card
describes the model family and the intended evaluation protocol; it does not
claim benchmark results.

## Variants and parameter policy

| Variant | Target parameters | Role | Status |
|---|---:|---|---|
| `EEGNeoBERT-Tiny` | ~6M | edge / lower-bound scaling point | target config |
| `EEGNeoBERT` | **29.0M** | reference anchor | implemented default |
| `LUNAEGNeoBERT` | **30.8M** | temporal-on-latent anchor | implemented |
| `EEGNeoBERT-Main` | ~90M | main upper-bound | target config |
| `EEGNeoBERT-Upper` | ~200M | scaling check on high-density data | target config |
| `EEGNeoBERT-Stress` | ~300M | optional stress test, not default | target config |

Parameter counts above are nominal design targets; exact counts depend on
stem, heads, decoder, and register-token choices. The implemented defaults
are verified at 29.0M and 30.8M.

### Parameter accounting convention

Every parameter count in this card is the **encoder**: the trunk plus its
input patch stem. It excludes pretraining-only heads and the EMA teacher copy,
which are discarded at release but do change the training-time memory budget.
Two numbers must therefore be reported together:

| Component | Anchor (`EEGNeoBERT`) | Counted as "model size"? |
|---|---:|---|
| Trunk (12 blocks: QKV, Wo, SwiGLU, RMSNorm, QK-norm, LayerScale) | 28.99 M | yes |
| Patch stem (`Linear(patch_len, hidden)` + LayerNorm) | 0.016 M | yes |
| Mask token | 0.0004 M | yes |
| **Encoder total** | **29.02 M** | — |
| JEPA predictors (3 depths, 448→256→448) | 0.69 M | no, training only |
| EMA target copy (frozen trunk replica) | 29.00 M | no, training only |

SwiGLU width is `8 * ((int(2 * intermediate_size / 3) + 7) // 8)`, i.e. 1200
for `intermediate_size = 1792`, not 1792. Accounting for the nominal FFN width
inflates the anchor by a third.

Two consequences worth stating up front:

- **The stem is not free once patch geometry moves.** A linear stem is
  `patch_len * hidden`, so it is 0.016 M at 32 samples/token and 0.059 M at
  128 samples/token. It stays negligible for this family, but a per-device
  input adapter (one projection per recording modality, as in Meta's Universal
  Brain Model, where a 1.6 M encoder ships with 46 M of input projections) can
  outgrow the encoder at small sizes. Device adapters must be reported in the
  second column, never folded into "model size".
- **Training peak memory is set by encoder + predictors + EMA copy, not by the
  encoder alone.** At the anchor that is 58.7 M parameters of state, roughly
  double what the headline number suggests.

### Why not default to 300M+

The early EEG-FM literature spans **3.3M–1.7B** parameters, and many headline
models fall in the **200–500M** range, but the evidence for monotonic scaling
is weak:

- A **7M** general time-series model is competitive with **370M** LaBraM on
  several EEG tasks, and **3M** BIOT remains competitive on short-window tasks.
- The critical review of ten early EEG-FMs reports only marginal model-scaling
  gains and weak data-scaling evidence; LaBraM's data scaling plateaus after
  roughly 1,000 hours on TUAB/TUEV.
- The whole-brain zebrafish model scales by factorising attention over neurons
  and time, not by simply increasing parameter count.

Therefore the recommended progression is **6M → 30M → 90M**, with **200M**
as the real scaling upper-bound and **300M** only as an optional stress test.
Parameter count is not a quality metric; evaluate frozen probes, OOD transfer,
and effective rank together.

## Architecture

### Input and tokenisation

- Input: `(batch, time_windows, channels, patch_samples)`.
- Default signal geometry: **256 Hz**, **15 s** windows, `patch_samples=128`
  (0.5 s), giving **30 temporal patches per channel per window**.
- Each token carries a continuous 4D coordinate `(x, y, z, t)`; channel order
  is not a fixed vocabulary.
- Channel count is bucketed as B0–B3 (`<=24`, `25–36`, `37–64`, `65–128`)
  with padding and a validity mask; invalid channels are masked, never
  spatially interpolated.

### `EEGNeoBERT`

- Patch stem variants: linear, multiscale, spectral, hybrid. The **locked
  default is `hybrid`** (linear + multi-scale conv + log-FFT): it is the only
  component that beat a matched random-init control on both the MI and
  eyes-open/closed frozen probes (21 held-out subjects, 3 seeds, p<=0.002).
- 12-layer reference `HybridStack` with repeating `t, s, t, f` blocks:
  temporal attention, spatial attention, temporal attention, full
  cross-axis attention.
- 4D RoPE over physical electrode coordinates and time.
- RMSNorm, SwiGLU, QK normalisation, layer-scale initialisation, BEiT/LaBraM
  style residual initialisation.
- No Mamba/SSM backbone.
- Optional: SPD covariance whitening, Legendre spherical prior, windowed
  dilated temporal attention, register tokens, query unification.

### `LUNAEGNeoBERT`

- Compresses channels `C -> Q` immediately after the patch stem.
- Runs the temporal/spatial stack on `(B, T, Q, H)` rather than `(B, T, C, H)`,
  reducing temporal complexity from `O(C T^2)` to `O(Q T^2)`.
- A lightweight coordinate-queried decoder expands latent states back to
  `(B, T*C, H)` so existing per-channel JEPA objectives, maskers, and probes
  work unchanged.
- `return_latents=True` exposes the compact latent sequence.

### Outputs

Both backbones return all layer hidden states plus the final normalised state.
The reference objective uses the outputs at depths **3, 7, and 12** for
multi-depth JEPA.

## Pretraining objective

Reference configuration:

- Multi-depth JEPA latent prediction with an EMA target encoder.
- Temporally-centred SIGReg regularisation (`sigreg_weight=0.05`,
  `sigreg_temporally_centered=true`); VICReg is off in the locked recipe.
- Masking: **full-channel time blocks only** — `span_choices=[3, 4, 5]`
  patches (1.5-2.5 s) at a 50% budget, with channel/bilateral/spatial
  probabilities set to 0. Mixing small-radius spatial masks lets the encoder
  interpolate a masked token from visible neighbours at the same timestamp and
  removes the gain over a random-init encoder.
- Optional conditional flow-matching reconstruction head (`use_cfm`), disabled
  in the reference anchor.
- Optional contrastive, subject-adversarial, quantile, FFT, summary, and
  visible-token heads; all disabled in the reference config.

The objective is intentionally representation-first. Voltage reconstruction is
an optional auxiliary test, not the default learning signal.

## Training data

The reference data plan is the first-batch corpus in
[`conf/eeg_sources.yaml`](conf/eeg_sources.yaml), documented in
[`EEG-Datasets.md`](EEG-Datasets.md). The numbers below are **planning
estimates**, not a measured corpus:

- ~95k hours across I-CARE, TUH TUEG, NMT, HBN, TDBrain, HarMNqEEG,
  OpenNeuro ds005385, and LEMON.
- ~4.5 TB raw-equivalent input; ~3.9 TB 256 Hz int16 shards before QC
  rejection, or ~2.8–3.3 TB after 70–85% QC pass.
- Native channels only; no interpolation of `<19ch` corpora.
- Held-out datasets and subject IDs are excluded before shard writing.
- TUH held-out patients must be supplied via `heldout_subject_ids_file`.
- Subject-level train/val split uses explicit IDs or a stable hash.

This card does not grant access to any dataset. Each source retains its own
license, data-use agreement, and citation requirements.

## Intended use

- Research on EEG representation learning and self-supervised pretraining.
- Frozen linear/attentive probing and parameter-efficient adaptation.
- Full fine-tuning for EEG classification, regression, sleep staging,
  seizure/event detection, and BCI decoding, subject to task-specific
  validation.
- Cross-montage and cross-device research when physical electrode coordinates
  are available.
- Feature extraction for downstream neuroscience experiments.

## Out-of-scope use

- Clinical diagnosis, treatment selection, or any regulated medical decision.
- Safety-critical BCI, neurostimulation, or closed-loop control without
  independent validation.
- Identifying individuals or reconstructing sensitive personal information.
- Claiming generalization to a new hospital, device, population, or pathology
  without external validation.
- Using the model as a substitute for qualified clinical EEG review.

## Evaluation protocol

The model card will be updated with checkpoint-specific numbers only after the
following are run:

- Frozen linear probe and attentive probe on held-out subjects.
- Full fine-tuning and parameter-efficient adaptation.
- Cross-montage zero-shot transfer (64/128 → 19 → 8 channels).
- Leave-one-hospital-out and held-out clinical pathology evaluation.
- 30 s test-time adaptation gain on unseen subjects.
- Optional bad-channel reconstruction and spatial upsampling if the CFM head
  is enabled.
- Scaling diagnostics: validation loss, probe accuracy, OOD accuracy,
  effective rank / stable rank / participation ratio by layer.

**No benchmark numbers are reported in this card yet.**

### Scaling experiment

| Arm | Parameters | Data | Purpose |
|---|---:|---|---|
| Gatekeeper | 3–7M | compact / general time-series baseline | detect whether scaling is needed |
| Tiny | ~6M | D2/D3 10k h | lower bound |
| Anchor | 29–31M | D2/D3 10k h | main reference |
| Main upper | ~90M | D2/D3 10k h | main scaling point |
| Scaling upper | ~200M | D1 10k h | high-density scaling check |
| Stress | ~300M | D1 10k h | optional, single run |

The 200M/300M arms should use high-density data; otherwise the token/parameter
ratio confounds model capacity with data scarcity. A larger model is retained
only if it improves frozen/OOD probes, not merely training loss.

## Limitations

- **Data heterogeneity:** channel layouts, references, sampling rates,
  artifacts, and acquisition hardware vary widely.
- **Domain shift:** cross-subject, cross-site, and cross-device generalization
  is not guaranteed.
- **Label scarcity:** many EEG tasks have small labeled sets; full fine-tuning
  can overfit.
- **Low intrinsic dimensionality:** EEG is spatially mixed and noisy; larger
  models can learn low-rank or collapsed representations.
- **Scaling is not monotonic:** the literature does not establish a clear EEG
  scaling law; parameter count alone is not evidence of quality.
- **Synthetic data:** BEM-generated montages can introduce forward-model and
  domain gaps; they are not a substitute for real recordings.
- **Held-out leakage:** TUH/TUAB/TUEV and other evaluation subjects must be
  excluded at patient level, not just at dataset level.
- **No clinical validation:** no regulatory clearance, prospective study, or
  clinical endpoint has been established.

## Ethical and legal considerations

- EEG can be sensitive biometric and health data. Use de-identified,
  consented, or appropriately governed data only.
- Do not attempt subject re-identification from embeddings.
- Respect each dataset's license and access conditions; this repository's MIT
  license does not relicense third-party data.
- Report model limitations and evaluation scope alongside any deployment.
- This model is not a medical device and must not be used for diagnosis or
  treatment without independent regulatory and clinical review.

## How to use

```python
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT

model = EEGNeoBERT(EEGModelConfig())
# tokens: (B, T, C, P), coords: (B, T, C, 4), valid: (B, T, C)
hidden_states = model(tokens, coords, valid=valid)
```

For the compact latent path:

```python
from neobert.eeg.model import LUNAEGNeoBERT

model = LUNAEGNeoBERT(EEGModelConfig())
hidden_states = model(tokens, coords, valid=valid, return_latents=True)
```

The data pipeline and shard format are documented in
[`neobert/eeg/shards.py`](neobert/eeg/shards.py) and
[`conf/eeg_pretraining.yaml`](conf/eeg_pretraining.yaml).

## References

Architecture and training influences:

- [NeoBERT](https://arxiv.org/abs/2502.19587) — modern encoder-only recipe,
  RMSNorm, SwiGLU, RoPE, deep-narrow scaling.
- [ModernBERT](https://arxiv.org/abs/2412.13663) — long-context modern
  bidirectional encoder.
- [LaBraM](https://arxiv.org/abs/2405.18765) — EEG patch tokenisation and
  parameter-scale reference.
- [EEG-JEPA](https://arxiv.org/abs/2608.00114) — multi-depth latent prediction.
- [CBraMod](https://arxiv.org/abs/2412.07236) — criss-cross EEG modelling and
  compact-model evidence.
- [REVE](https://arxiv.org/abs/2510.21585) — 4D positional encoding and
  large-scale EEG pretraining.
- [LUNA](https://proceedings.neurips.cc/paper_files/paper/2025/file/66969a9e6bd7a26dfeccea7227178ca7-Paper-Conference.pdf)
  — topology-agnostic latent channel unification.
- [SPERA](https://arxiv.org/abs/2610.10571) — spherical prior and factorised
  spatiotemporal attention.
- [S-CEReBrO](https://arxiv.org/abs/2607.27913) — windowed alternating
  attention and long-context EEG monitoring.
- [ZUNA](https://arxiv.org/abs/2607.27308) — masked diffusion autoencoding for
  EEG reconstruction and spatial super-resolution.
- [CortexMAE](https://arxiv.org/abs/2510.13768) — fMRI MAE scaling and
  saturation evidence.

Scaling, evaluation, and rank context:

- [Are foundation models useful feature extractors for EEG analysis?](https://arxiv.org/abs/2502.21086)
  — 7M general time-series models competitive with 370M EEG-specific models;
  linear probing is weaker than fine-tuning.
- [EEG Foundation Models: A Critical Review](https://arxiv.org/abs/2507.11783)
  — ten early EEG-FMs, 3.3M–1.7B parameters, weak scaling evidence, and
  heterogeneous evaluation.
- [A Sensing Whole Brain Zebrafish Foundation Model](https://arxiv.org/abs/2510.27366)
  — sparse/factorised attention scaling over neurons and time.
- [Rank Diminishing in Deep Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2022/file/d5cd70b708f726737e2ebace18c3f71b-Paper-Conference.pdf)
  — depth/training can reduce representation rank; rank should be measured,
  not assumed from parameter count.

## Model card metadata

- Version: `0.1` (architecture and evaluation-plan card)
- Last updated: `2026-12-09`
- Code license: MIT
- Checkpoint license: to be specified with the first public checkpoint release
- Contact: repository issue tracker
