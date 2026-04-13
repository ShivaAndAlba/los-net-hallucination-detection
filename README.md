# LOS-Net: Hallucination Detection in LLMs

**Authors:** Gosha Mirsoyan & Ze'ev Roman Gronovsky

Final project reproducing and extending [LOS-Net](https://arxiv.org/abs/2406.15927) — a lightweight hallucination detector that operates on the full token distribution sequence (TDS) and actual token probabilities (ATP) from LLM decoding, without accessing model internals.

---

## What We Did

1. **Reproduced** the LOS-Net baseline on all 9 LLM × dataset combinations (3 LLMs × 3 datasets, 3 seeds each), within 1–4 AUC points of paper results.
2. **Improved** the architecture in three stages:
   - **TempConv**: residual temporal convolution over the projected TDS (75/25 capacity split) → **+2.56% avg AUC**
   - **CosSim**: cosine similarity branch measuring distributional rotation between consecutive token distributions → further gains on Movies
   - **CosSimV2**: adds per-position entropy as a second CNN channel (rotation + uncertainty)
3. **Compared** against logit probes, ATP-only models (MLP + Transformer), and P(True).
4. **Generalized** to Qwen2.5-7B, zero-shot cross-LLM transfer, multi-LLM training, and HaluEval (cross-dataset transfer).
5. **Ablated** each component systematically; interpreted attention maps, conv filters, and saliency.

### Key Results (AUC %)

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

---

## Repository Layout

```
.
├── main.py                   # Training entrypoint (run from project root)
├── main_project.ipynb        # Full project notebook (Colab)
├── Los_net_env.yaml          # Conda environment
├── utils/
│   ├── Architectures.py      # Baseline LOS-Net
│   ├── Architectures_Improved.py  # TempConv, CosSim, CosSimV2
│   ├── Architectures_utils.py
│   ├── args.py               # CLI argument definitions
│   ├── combined_dataset.py   # Dataset class for TDS+ATP tensors
│   ├── combined_dataset_cts.py
│   ├── constants.py          # Dataset/LLM name registries
│   ├── dataset_preprocess.py
│   ├── ablation_runner.py    # Runs ablation sweeps (called by notebook)
│   ├── zero_shot_eval.py     # Cross-LLM transfer evaluation
│   ├── train_cts.py          # CTS variant training
│   ├── logger.py
│   ├── file_io.py
│   ├── logits_handler.py
│   ├── generation_utils.py   # LLM generation + TDS/ATP extraction
│   ├── LLM_helpers.py
│   ├── preprocess_datasets.py
│   ├── combine_data.py
│   ├── results_extraction/   # Plot and sweep result utilities
│   └── ...
├── scripts/
│   ├── generate_DC_raw_datasets.sh
│   ├── generate_HD_raw_datasets.sh
│   └── preprocess_raw_datasets_LOS.sh
├── saved_models/             # Baseline checkpoints (.pth)
├── saved_models_tempconv75/  # TempConv checkpoints
├── saved_models_cossim/      # CosSim checkpoints
├── saved_models_cossimv2/    # CosSimV2 checkpoints
├── saved_models_ablation/    # Ablation study checkpoints
├── results/                  # Text logs from training runs
├── sweeps/                   # W&B sweep configs
├── logs/                     # App logs
└── images/                   # All figures (EDA, results, interpretability)
```

---

## Setup

```bash
conda env create -f Los_net_env.yaml
conda activate los_net_env
```

The project is designed to run in **Google Colab** with data on Google Drive under `MyDrive/Beyond-next-token-probabilities/`. The notebook mounts Drive and sets up paths automatically (Cell 2).

---

## Running Experiments

All training is done via `main.py` from the project root. Example:

```bash
python main.py \
  --LLM "mistralai/Mistral-7B-Instruct-v0.2" \
  --train_dataset movies --test_dataset movies_test \
  --base_pre_processed_data_dir /path/to/pre_processed_data \
  --probe_model LOS-Net-TempConv --tds_ratio 0.75 \
  --hidden_dim 128 --num_layers 1 --heads 8 --dropout 0.3 \
  --lr 1e-4 --weight_decay 0.001 --batch_size 64 \
  --seed 0 --num_epochs 300 --patience 30 \
  --topk_preprocess 1000 --topk_dim 1000 \
  --input_type LOS --input_output_type output
```

**`--probe_model` options:** `LOS-Net` (baseline), `LOS-Net-TempConv`, `LOS-Net-CosSim`, `LOS-Net-CosSimV2`

**LLMs used:** `mistralai/Mistral-7B-Instruct-v0.2`, `meta-llama/Meta-Llama-3-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`  
**Datasets:** `imdb`, `movies`, `hotpotqa`, `halueval`

---

## Data

Pre-processed data (`.pt` files with `tds`, `atp`, `labels` tensors) lives on Google Drive and is not tracked in this repo. Each file is produced by running the LLM on a QA dataset, saving the top-K token probability distributions at each decoding step, and z-normalizing them. Labels are verified with Claude (Sonnet) to fix string-matching errors in the original pipeline.

---

## Architecture

LOS-Net takes two inputs per sample:
- **TDS** (Token Distribution Sequence): `[T=100, K=1000]` — top-K probability ranks at each position, z-normalized
- **ATP** (Actual Token Probability): `[T=100, 1]` — log-probability of the chosen token at each position

The baseline projects TDS → `d_model`, concatenates ATP rank embedding, runs a Transformer encoder, and pools to a binary classifier.

**TempConv** inserts a residual 3-tap depthwise conv over TDS before projection, letting the model learn local temporal patterns the fixed-window attention misses. The 75/25 capacity split (75% of `hidden_dim` to TDS, 25% to ATP) was found via ablation to be the key contributor.
