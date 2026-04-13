# LOS-Net: Hallucination Detection in LLMs

**Authors:** Gosha Mirsoyan & Ze'ev Roman Gronovsky

> Reproducing and extending [LOS-Net](https://arxiv.org/abs/2406.15927) — a lightweight hallucination detector that reads the full token probability distribution at each decoding step, without accessing model weights or internals.
>
> **Bottom line: a 3-tap temporal convolution over the token distribution sequence gives a consistent +2.56% average AUC improvement across 27 runs (3 LLMs × 3 datasets × 3 seeds), with further gains from distribution-aware signal branches.**

---

## Why This Problem Matters

LLMs produce fluent, confident text even when they fabricate facts. Detecting hallucinations *post-hoc* — without rerunning the model or accessing its weights — is a practical requirement for production systems. LOS-Net does this by treating the sequence of token probability distributions as a signal: hallucinated tokens leave a different "fingerprint" in the distribution than correct ones.

---

## What We Built

We started from a faithful reproduction of the LOS-Net paper and extended it in three stages, each motivated by EDA findings.

### Stage 1 — Reproduce the Baseline

We ran the original LOS-Net on all 9 LLM × dataset combinations (Mistral-7B, LLaMA-3-8B, Qwen2.5-7B × IMDB, Movies, HotpotQA), 3 seeds each. Results land within 1–4 AUC points of the paper — close enough to confirm the implementation, with the gap explained by greedy vs. sampling differences in generation.

### Stage 2 — TempConv: Learned Temporal Patterns

**Motivation:** EDA showed that hallucinations correlate with *how the distribution changes between consecutive tokens*, not with the distribution at any single token. The baseline Transformer sees all positions but has no inductive bias for local temporal transitions.

**What we did:** Insert a residual 3-tap depthwise convolution over the TDS before the Transformer projection. The kernel `[t-1, t, t+1]` slides over the 100-position sequence, learning which local transitions predict hallucination. We also tuned the capacity split between the TDS and ATP branches.

**Finding:** The 75/25 split (75% of `hidden_dim` to TDS, 25% to ATP) was the single biggest contributor in ablation — removing it alone cost **−9.31 AUC**. The convolution itself added another **+2–3 AUC** on top.

**Result: +2.56% average AUC across all 9 combinations.**

### Stage 3 — CosSim: Distributional Rotation

**Motivation:** TempConv works in the *projected* space. We hypothesized that hallucinations also cause abrupt *rotations* in the raw 1000-dim distribution space — a signal that projection might compress away.

**What we did:** Add a parallel branch that computes cosine similarity between consecutive TDS vectors in the raw space, producing a `[T-1]` sequence of rotation scores. A small CNN encodes this sequence and its output is concatenated with the TempConv branch before the classifier.

**Result:** Marginal average improvement, but consistent **+1.7 AUC on LLaMA-Movies** — a dataset with abrupt, localized hallucinations where distributional rotation is most salient.

### Stage 4 — CosSimV2: Rotation + Uncertainty

**Motivation:** Rotation tells us *where* the distribution shifts. Entropy tells us *how uncertain* the model is at each position. Combining both gives the classifier a richer temporal signal.

**What we did:** Stack entropy as a second input channel alongside cosine similarity in the CNN branch — same architecture, two-channel input.

**Result:** Best overall model. Consistent gains on top of TempConv across most configurations, particularly on HotpotQA where uncertainty correlates with factual gaps.

---

## Results

### Full Comparison (AUC %)

| LLM | Dataset | Baseline | TempConv | CosSim | CosSimV2 |
|---|---|---|---|---|---|
| Mistral | IMDB | 95.7 | 95.6 | 95.9 | **96.1** |
| Mistral | Movies | 68.9 | 73.5 | 73.6 | 73.3 |
| Mistral | HotpotQA | 72.0 | 73.5 | 73.3 | **73.8** |
| LLaMA | IMDB | 90.2 | 90.4 | 90.3 | **90.7** |
| LLaMA | Movies | 74.8 | 77.4 | 79.1 | **79.4** |
| LLaMA | HotpotQA | 71.1 | 75.8 | 75.0 | **75.7** |
| Qwen | IMDB | 86.5 | **87.6** | 88.0 | 87.0 |
| Qwen | Movies | 82.4 | **85.3** | 84.4 | 84.2 |
| Qwen | HotpotQA | 73.3 | 76.6 | 76.5 | **77.8** |
| **Avg** | | **79.4** | **81.9** | **82.1** | **82.3** |

### vs. Baselines (Mistral, averaged across datasets)

| Method | Avg AUC |
|---|---|
| Logit Probe (mean ATP) | ~55% |
| ATP-only MLP | ~60% |
| ATP-only Transformer | ~65% |
| P(True) | ~50% |
| **LOS-Net Baseline** | **79.4%** |
| **TempConv (ours)** | **81.9%** |
| **CosSimV2 (ours)** | **82.3%** |

### Generalization Experiments

- **Qwen2.5-7B (top-100 TDS):** TempConv generalizes to a new LLM architecture with no retuning — consistent gains on all 3 datasets.
- **Zero-shot cross-LLM transfer:** Train on Mistral, test on LLaMA (same dataset). Off-diagonal AUC drops ~5–10% vs. matched training, showing partial transferability of the learned temporal patterns.
- **Multi-LLM training:** A single model trained on combined Mistral + LLaMA data matches or exceeds single-LLM training on most configurations.
- **HaluEval (cross-dataset):** ~65% AUC for both Baseline and TempConv — the gap narrows due to sparser features (top-100 TDS) and noisier generation, which we analyze in the notebook.

---

## Architecture

```
Input per sample
├── TDS  [T=100, K=1000]   top-K probability ranks, z-normalized
└── ATP  [T=100, 1]        log-prob of the chosen token

Baseline (LOS-Net)
  TDS ──► Linear projection ──► d_model
  ATP ──► rank embedding        │
                                ▼
                         Transformer encoder
                                │
                            CLS pool ──► classifier

TempConv (ours)
  TDS ──► 3-tap depthwise conv (residual) ──► Linear projection ──► 0.75 × d_model
  ATP ──► rank embedding                                          ──► 0.25 × d_model
                                                concat ──► Transformer ──► classifier

CosSimV2 (ours)
  TDS ──► TempConv branch  (as above)
  TDS ──► cosine_similarity(TDS[t], TDS[t-1])  [T-1]  ─┐
  TDS ──► per-position entropy                  [T]    ─┴► 2-channel CNN ──► concat ──► classifier
```

---

## Ablation Summary

We isolated 13 components across Mistral × HotpotQA (the most informative configuration):

| Ablation | Δ AUC vs. full TempConv |
|---|---|
| Remove 75/25 split (back to 50/50) | −9.31 |
| Remove temporal convolution | −2.8 |
| Remove ATP difference features | −1.4 |
| Truncate sequence to 50 positions | −1.1 |
| Remove residual connection in conv | −0.6 |

The 75/25 capacity split dominates — the ATP branch needs less capacity than the TDS branch to contribute effectively.

---

## Interpretability

Three complementary analyses in Section 7 of the notebook:

- **Attention maps:** TempConv models concentrate attention on local windows (3–5 positions) rather than spreading uniformly — consistent with the conv's inductive bias.
- **Learned conv filters:** The 3-tap kernels converge to edge-detector and smoothing patterns, confirming they detect local distribution transitions.
- **Gradient saliency:** Hallucinated samples show saliency concentrated at the onset of the hallucinated span; correct samples show diffuse saliency — explaining why temporal locality helps.

---

## Setup

```bash
conda env create -f Los_net_env.yaml
conda activate los_net_env
```

Designed to run in **Google Colab** with data on Google Drive. The notebook (`main_project.ipynb`) mounts Drive and configures all paths automatically.

---

## Running Experiments

```bash
# Baseline
python main.py \
  --LLM "mistralai/Mistral-7B-Instruct-v0.2" \
  --train_dataset movies --test_dataset movies_test \
  --base_pre_processed_data_dir /path/to/pre_processed_data \
  --probe_model LOS-Net \
  --hidden_dim 128 --num_layers 1 --heads 8 --dropout 0.3 --pool cls \
  --lr 1e-4 --weight_decay 0.001 --batch_size 64 \
  --seed 0 --num_epochs 300 --patience 30 \
  --topk_preprocess 1000 --topk_dim 1000 \
  --input_type LOS --input_output_type output

# TempConv (our improvement)
python main.py ... --probe_model LOS-Net-TempConv --tds_ratio 0.75

# CosSim
python main.py ... --probe_model LOS-Net-CosSim --tds_ratio 0.75

# CosSimV2
python main.py ... --probe_model LOS-Net-CosSimV2 --tds_ratio 0.75
```

---

## Repository Layout

```
.
├── main.py                        # Training entrypoint
├── main_project.ipynb             # Full project notebook (EDA → results → interpretability)
├── Los_net_env.yaml               # Conda environment
├── utils/
│   ├── Architectures.py           # Baseline LOS-Net
│   ├── Architectures_Improved.py  # TempConv, CosSim, CosSimV2
│   ├── args.py                    # CLI argument definitions
│   ├── combined_dataset.py        # Dataset class (TDS + ATP tensors)
│   ├── constants.py               # Dataset/LLM registries
│   ├── dataset_preprocess.py      # Preprocessing pipeline
│   ├── ablation_runner.py         # Ablation sweep runner
│   ├── zero_shot_eval.py          # Cross-LLM transfer evaluation
│   ├── generation_utils.py        # LLM generation + TDS/ATP extraction
│   └── results_extraction/        # Plotting utilities
├── scripts/                       # Shell scripts for raw data generation
├── saved_models*/                 # Checkpoints per architecture
├── results/                       # Training logs
└── images/                        # All figures
```

---

## Limitations

- Data requires running the target LLM with greedy decoding; not plug-and-play with arbitrary model APIs.
- TempConv gains are smaller on IMDB (near-ceiling baseline) and HaluEval (sparse TDS, noisy generation).
- Zero-shot cross-LLM transfer degrades ~5–10% AUC — learned patterns are partially LLM-specific.
