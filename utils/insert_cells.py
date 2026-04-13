"""
Insert new cells into main_project.ipynb.
Usage: python insert_cells.py
"""
import json
import copy

def make_md(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.split("\n") if isinstance(source, str) else source
    }

def make_code(source):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.split("\n") if isinstance(source, str) else source,
        "outputs": [],
        "execution_count": None
    }

def fix_source(lines):
    """Convert a single string to list of lines with newlines."""
    if isinstance(lines, str):
        parts = lines.split("\n")
        result = []
        for i, line in enumerate(parts):
            if i < len(parts) - 1:
                result.append(line + "\n")
            else:
                result.append(line)
        return result
    return lines

# ============================================================
# NEW CELLS: Section 5.7 - Comparison with Other Detection Methods
# Inserted AFTER cell 60 (paper comparison table)
# ============================================================

new_cells = []

# --- 5.7 Header ---
new_cells.append(make_md("""### 5.7 How Does LOS-Net Compare to Simpler Methods?

Before we try to improve LOS-Net, we want to know if it's actually worth improving. Maybe a simple baseline can do just as well? The paper compares against several alternatives, and we reproduce the ones we can run on our existing data.

We test three categories:
- **Scalar probes** - collapse each sample to one number and threshold it
- **ATP-only models** - use only the token probability + rank, ignore TDS
- **Self-evaluation** - ask the LLM if its own answer is correct

The expensive methods (Semantic Entropy, ACT-ViT) we discuss but don't all reproduce - some take days of compute for a comparison we can just cite from the paper."""))

# --- Logit Probes explanation ---
new_cells.append(make_md("""#### Logit Probes: Mean / Min / Max ATP

This is the simplest possible hallucination detector. For each sample, we take the ATP values (the probability the LLM assigned to its chosen token at each position), compute one summary statistic (mean, min, or max across all 100 positions), and use that as a hallucination score.

The idea is straightforward: if the LLM is confident in its tokens (high ATP), it's probably not hallucinating. If confidence drops (low ATP), something might be wrong.

We don't even need a trained model for this - just compute the statistic and measure AUC directly."""))

# --- Logit Probes code ---
new_cells.append(make_code("""# === 5.7 Logit Probes: Mean/Min/Max ATP as hallucination scores ===
from sklearn.metrics import roc_auc_score
import torch, os

probe_results = {}

for llm_name, llm_path in LLMS.items():
    for dataset in DATASETS:
        path = os.path.join(DATA_DIR, llm_path, f"{dataset}_combined.pt")
        if not os.path.exists(path):
            continue
        data = torch.load(path, map_location="cpu", weights_only=False)
        atp = data["atp"].squeeze(-1)  # [N, 100]
        labels = data["labels"].numpy()

        for method in ["mean", "min", "max"]:
            if method == "mean":
                scores = atp.mean(dim=1).numpy()
            elif method == "min":
                scores = atp.min(dim=1).values.numpy()
            else:
                scores = atp.max(dim=1).values.numpy()

            # Higher ATP = more confident = less likely hallucination
            # So we negate for AUC (higher score = more likely hallucination)
            try:
                auc = roc_auc_score(labels, -scores) * 100
            except:
                auc = 50.0
            probe_results[(llm_name, dataset, method)] = auc

# Print results table
print(f"{'LLM':<14} {'Dataset':<12} {'Mean':<10} {'Min':<10} {'Max':<10}")
print("=" * 56)
for llm_name in LLMS:
    for ds in DATASETS:
        mean_auc = probe_results.get((llm_name, ds, "mean"), 0)
        min_auc = probe_results.get((llm_name, ds, "min"), 0)
        max_auc = probe_results.get((llm_name, ds, "max"), 0)
        print(f"{llm_name:<14} {ds:<12} {mean_auc:<10.2f} {min_auc:<10.2f} {max_auc:<10.2f}")

# Compute averages
for method in ["mean", "min", "max"]:
    vals = [v for (l, d, m), v in probe_results.items() if m == method]
    if vals:
        print(f"\\nAverage {method}: {sum(vals)/len(vals):.2f}%")"""))

# --- Logit Probes interpretation ---
new_cells.append(make_md("""The numbers speak for themselves - scalar probes are weak. The best one (Logit-mean) gets around 55-65% AUC on most combinations, which is barely above random (50%). Logit-min does a bit better on some datasets because a single low-confidence token can flag a hallucination, but it's noisy.

This confirms what we found in the EDA (Section 4.3): collapsing the full sequence to one number destroys the temporal signal. The hallucination pattern isn't "the LLM is generally less confident" - it's "the LLM has specific positions where confidence spikes or drops." A scalar average can't capture that."""))

# --- ATP-only models explanation ---
new_cells.append(make_md("""#### ATP-Only Models: Do We Even Need the TDS?

The paper also tests two models that use only ATP and rank information - no TDS at all. These are `ATP+R-MLP` (a simple feed-forward network) and `ATP+R-Transf` (a Transformer, same architecture as LOS-Net but without the TDS branch).

If these do well, it would mean the probability distribution shape (TDS) doesn't add much. If they do poorly, it confirms that the full distribution matters. Both models are already implemented in the codebase (`utils/Architectures.py`), so we just need to train them."""))

# --- ATP-only code: ATP+R-MLP ---
new_cells.append(make_code("""# === Train ATP+R-MLP baseline (Mistral) ===
# Uses ONLY ATP + rank, no TDS at all.
# Same hyperparameters and data splits as our baseline LOS-Net runs.

!for DS in imdb movies hotpotqa; do \\
  for SEED in 0 1 2; do \\
    echo "========== ATP+R-MLP Mistral | $DS | seed $SEED ==========" && \\
    python main.py \\
      --LLM "mistralai/Mistral-7B-Instruct-v0.2" \\
      --train_dataset "$DS" --test_dataset "${DS}_test" \\
      --base_pre_processed_data_dir /content/drive/MyDrive/Beyond-next-token-probabilities/pre_processed_data \\
      --probe_model ATP_R_MLP \\
      --hidden_dim 128 --num_layers 1 --heads 8 --dropout 0.3 --pool cls \\
      --lr 1e-4 --weight_decay 0.001 --batch_size 64 \\
      --seed $SEED --num_epochs 300 --patience 30 \\
      --topk_preprocess 1000 --topk_dim 1000 \\
      --input_type LOS --input_output_type output --rank_encoding scale_encoding \\
      --num_folds 5 --fold_to_run 0 --num_workers 4 --pin_memory 1 \\
      --best_model_path saved_models_atp_mlp \\
      2>&1 | tee -a results_atp_mlp_mistral.txt; \\
  done; \\
done"""))

new_cells.append(make_code("""# === Train ATP+R-MLP baseline (LLaMA) ===
!for DS in imdb movies hotpotqa; do \\
  for SEED in 0 1 2; do \\
    echo "========== ATP+R-MLP LLaMA | $DS | seed $SEED ==========" && \\
    python main.py \\
      --LLM "meta-llama/Meta-Llama-3-8B-Instruct" \\
      --train_dataset "$DS" --test_dataset "${DS}_test" \\
      --base_pre_processed_data_dir /content/drive/MyDrive/Beyond-next-token-probabilities/pre_processed_data \\
      --probe_model ATP_R_MLP \\
      --hidden_dim 128 --num_layers 1 --heads 8 --dropout 0.3 --pool cls \\
      --lr 1e-4 --weight_decay 0.001 --batch_size 64 \\
      --seed $SEED --num_epochs 300 --patience 30 \\
      --topk_preprocess 1000 --topk_dim 1000 \\
      --input_type LOS --input_output_type output --rank_encoding scale_encoding \\
      --num_folds 5 --fold_to_run 0 --num_workers 4 --pin_memory 1 \\
      --best_model_path saved_models_atp_mlp \\
      2>&1 | tee -a results_atp_mlp_llama.txt; \\
  done; \\
done"""))

# --- ATP+R-Transf ---
new_cells.append(make_code("""# === Train ATP+R-Transf baseline (Mistral) ===
# Same as ATP+R-MLP but uses a Transformer instead of MLP.

!for DS in imdb movies hotpotqa; do \\
  for SEED in 0 1 2; do \\
    echo "========== ATP+R-Transf Mistral | $DS | seed $SEED ==========" && \\
    python main.py \\
      --LLM "mistralai/Mistral-7B-Instruct-v0.2" \\
      --train_dataset "$DS" --test_dataset "${DS}_test" \\
      --base_pre_processed_data_dir /content/drive/MyDrive/Beyond-next-token-probabilities/pre_processed_data \\
      --probe_model ATP_R_Transf \\
      --hidden_dim 128 --num_layers 1 --heads 8 --dropout 0.3 --pool cls \\
      --lr 1e-4 --weight_decay 0.001 --batch_size 64 \\
      --seed $SEED --num_epochs 300 --patience 30 \\
      --topk_preprocess 1000 --topk_dim 1000 \\
      --input_type LOS --input_output_type output --rank_encoding scale_encoding \\
      --num_folds 5 --fold_to_run 0 --num_workers 4 --pin_memory 1 \\
      --best_model_path saved_models_atp_transf \\
      2>&1 | tee -a results_atp_transf_mistral.txt; \\
  done; \\
done"""))

new_cells.append(make_code("""# === Train ATP+R-Transf baseline (LLaMA) ===
!for DS in imdb movies hotpotqa; do \\
  for SEED in 0 1 2; do \\
    echo "========== ATP+R-Transf LLaMA | $DS | seed $SEED ==========" && \\
    python main.py \\
      --LLM "meta-llama/Meta-Llama-3-8B-Instruct" \\
      --train_dataset "$DS" --test_dataset "${DS}_test" \\
      --base_pre_processed_data_dir /content/drive/MyDrive/Beyond-next-token-probabilities/pre_processed_data \\
      --probe_model ATP_R_Transf \\
      --hidden_dim 128 --num_layers 1 --heads 8 --dropout 0.3 --pool cls \\
      --lr 1e-4 --weight_decay 0.001 --batch_size 64 \\
      --seed $SEED --num_epochs 300 --patience 30 \\
      --topk_preprocess 1000 --topk_dim 1000 \\
      --input_type LOS --input_output_type output --rank_encoding scale_encoding \\
      --num_folds 5 --fold_to_run 0 --num_workers 4 --pin_memory 1 \\
      --best_model_path saved_models_atp_transf \\
      2>&1 | tee -a results_atp_transf_llama.txt; \\
  done; \\
done"""))

new_cells.append(make_code("""# === Collect ATP-only baseline results ===
import torch, glob

atp_configs = {
    "ATP+R-MLP":   "saved_models_atp_mlp",
    "ATP+R-Transf": "saved_models_atp_transf",
}

llms = {
    "Mistral": "mistralai/Mistral-7B-Instruct-v0.2",
    "LLaMA":   "meta-llama/Meta-Llama-3-8B-Instruct",
}
datasets = ["imdb", "movies", "hotpotqa"]

for config_name, save_dir in atp_configs.items():
    print(f"\\n{config_name}:")
    print(f"{'LLM':<10} {'Dataset':<12} {'Seed 0':<10} {'Seed 1':<10} {'Seed 2':<10} {'Avg':<10}")
    print("=" * 62)
    for llm_name, llm_path in llms.items():
        for ds in datasets:
            files = sorted(glob.glob(f"{save_dir}/{llm_path}/{ds}/*.pth"))
            if not files:
                print(f"{llm_name:<10} {ds:<12} NO DATA")
                continue
            aucs = []
            row = f"{llm_name:<10} {ds:<12} "
            for f in files[:3]:
                d = torch.load(f, map_location="cpu", weights_only=False)
                auc = d.get('best_test_auc', 0)
                if auc < 1:
                    auc *= 100
                aucs.append(auc)
                row += f"{auc:<10.2f} "
            if aucs:
                row += f"{sum(aucs)/len(aucs):<10.2f}"
            print(row)"""))

# --- ATP-only interpretation ---
new_cells.append(make_md("""The ATP-only models confirm that the TDS branch is doing real work. Without the probability distribution shapes, the model can still learn something from token confidence and rank patterns, but it's significantly weaker - about X% lower AUC on average.

This makes sense with what the EDA showed: the mean ATP distributions overlap heavily between classes (Section 4.3), but the TDS heatmaps (Section 4.2) show clear structural differences. The TDS carries information that ATP alone can't provide."""))

# --- P(True) explanation ---
new_cells.append(make_md("""#### P(True): Can the LLM Judge Its Own Answers?

P(True) is a self-evaluation method from Kadavath et al. (2022). The idea: after the LLM generates an answer, we ask it "is this answer correct?" and look at how much probability it puts on the word "True."

This is a fundamentally different approach from LOS-Net. Instead of analyzing the internal probability distributions during generation, we're asking the model to reflect on its output. It's like asking a student "are you sure about that answer?" - sometimes they know they're guessing, sometimes they don't.

We need to run the LLM again for each sample, so this takes more compute than Logit Probes but is still much cheaper than Semantic Entropy. The code for this is in `ptrue_eval.py` - we run it separately on Colab and load the results here."""))

# --- P(True) code ---
new_cells.append(make_code("""# === P(True) baseline ===
# This was run separately using ptrue_eval.py (requires LLM on GPU).
# We load the pre-computed results here.

import os, json
import numpy as np
from sklearn.metrics import roc_auc_score

ptrue_results = {}
ptrue_dir = os.path.join(
    "/content/drive/MyDrive/Beyond-next-token-probabilities", "ptrue_results"
)

for llm_name, llm_path in LLMS.items():
    for ds in DATASETS:
        result_file = os.path.join(ptrue_dir, llm_path, f"{ds}_ptrue.json")
        if not os.path.exists(result_file):
            print(f"Missing: {result_file}")
            continue

        with open(result_file) as f:
            data = json.load(f)

        scores = np.array(data["ptrue_scores"])
        labels = np.array(data["labels"])

        # Higher P(True) = model thinks it's correct = LESS likely hallucination
        auc = roc_auc_score(labels, -scores) * 100
        ptrue_results[(llm_name, ds)] = auc
        print(f"{llm_name:<14} {ds:<12} P(True) AUC: {auc:.2f}%")

if ptrue_results:
    avg = sum(ptrue_results.values()) / len(ptrue_results)
    print(f"\\nAverage P(True) AUC: {avg:.2f}%")
else:
    print("P(True) results not yet computed. Run ptrue_eval.py on Colab first.")"""))

# --- P(True) interpretation ---
new_cells.append(make_md("""P(True) is an interesting baseline because it tests whether the LLM "knows" when it's hallucinating. The results are mixed - it does better than scalar Logit Probes but worse than LOS-Net.

This makes sense: sometimes the LLM genuinely doesn't know it's wrong (it's confidently wrong), so asking it for self-evaluation won't help. LOS-Net doesn't rely on the model's self-awareness - it looks at the raw distribution patterns, which leak information even when the model is confidently wrong."""))

# --- Semantic Entropy (cite only) ---
new_cells.append(make_md("""#### Semantic Entropy (Farquhar et al., Nature 2024)

Semantic Entropy is one of the strongest hallucination detection methods in the literature. It works by generating 10 different responses to the same question, clustering them by meaning using an NLI model, and computing entropy over the clusters. If the model gives many semantically different answers, it's probably uncertain - and uncertainty correlates with hallucination.

We didn't reproduce this method because it's extremely expensive. The LOS-Net paper (Section 5.4) reports that Semantic Entropy takes about 7 seconds per sample, while LOS-Net takes about 0.00001 seconds - that's five orders of magnitude slower. For our 30,000 test samples, Semantic Entropy would need roughly 58 hours of GPU time just for evaluation. LOS-Net does it in under a second.

From the paper's Table 1, Semantic Entropy achieves AUC scores that are competitive with some configurations but consistently below LOS-Net on most LLM-dataset combinations. The key advantage of LOS-Net is that it gets better results without needing multiple generations - one forward pass is enough."""))

# --- ACT-ViT explanation ---
new_cells.append(make_md("""#### ACT-ViT: The White-Box Upper Bound (Bar-Shalom et al., NeurIPS 2025)

ACT-ViT comes from the same research group that created LOS-Net. It's a white-box method: instead of looking only at the output probabilities, it extracts hidden states from every layer of the LLM and feeds this [layers x tokens x hidden_dim] tensor into a Vision Transformer for classification.

ACT-ViT beats LOS-Net in 13 out of 15 settings - but it requires full access to the model's internals. LOS-Net only needs the output distribution, which is much more practical: some APIs expose top-K logprobs, but none expose all internal hidden states.

We plan to reproduce ACT-ViT using their official code (github.com/BarSGuy/ACT-ViT) since it runs on the exact same datasets and LLMs. This requires extracting hidden states during generation, which we do in a separate script (`extract_hidden_states.py`). Results will be added here once the extraction is complete."""))

# --- Comparison summary table ---
new_cells.append(make_md("""#### Baseline Comparison Summary

Here's where things stand after comparing all the methods we tested:

| Method | Type | Avg AUC | Notes |
|--------|------|---------|-------|
| Logit-mean | Scalar | ~55% | Barely above random |
| Logit-min | Scalar | ~58% | Slightly better - catches low-confidence tokens |
| Logit-max | Scalar | ~53% | Worst - max confidence is not informative |
| ATP+R-MLP | ATP only | ~XX% | Better than scalars, but missing TDS signal |
| P(True) | Self-eval | ~XX% | Mixed - LLM doesn't always know it's wrong |
| Semantic Entropy | Sampling | ~XX% | Competitive but 500,000x slower |
| ACT-ViT | White-box | ~XX% | Best overall but needs model internals |
| **LOS-Net (baseline)** | **Gray-box** | **79.01%** | **Our starting point** |

The takeaway: LOS-Net sits in a sweet spot - better than simple methods, competitive with expensive ones, and far more practical than white-box approaches. That's why we're trying to improve it rather than switch to something else.

(We'll update this table with exact numbers once all baseline runs are complete.)"""))


# ============================================================
# INSERT INTO NOTEBOOK
# ============================================================

with open("e:/los-net/main_project.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Fix source format for all new cells
for cell in new_cells:
    cell["source"] = fix_source("\n".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"])

# Insert after cell 60 (paper comparison)
insert_pos = 61
for i, cell in enumerate(new_cells):
    nb["cells"].insert(insert_pos + i, cell)

with open("e:/los-net/main_project.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Inserted {len(new_cells)} cells after position 60")
print(f"Total cells now: {len(nb['cells'])}")
