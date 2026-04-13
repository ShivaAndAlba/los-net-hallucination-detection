"""
ablation_runner.py - Run one ablation experiment across all LLM-dataset-seed combinations.

Usage (called from notebook):
    python ablation_runner.py --ablation_name B_no_conv \
        --probe_model LOS-Net-TempConv --tds_ratio 0.75 --disable_conv

Runs main.py for each of 3 LLMs x 3 datasets x 2 seeds = 18 training runs.
Results saved to saved_models_ablation/{ablation_name}/.
"""
import subprocess
import sys
import argparse

LLMS = [
    "mistralai/Mistral-7B-Instruct-v0.2",
    "meta-llama/Meta-Llama-3-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]

DATASETS = ["imdb", "movies", "hotpotqa"]

SEEDS = [0, 1]  # 2 seeds per combo (3 LLMs x 3 datasets x 2 seeds = 18 runs)

# Qwen uses top-100 TDS, Mistral/LLaMA use top-1000
TOPK = {
    "mistralai/Mistral-7B-Instruct-v0.2": 1000,
    "meta-llama/Meta-Llama-3-8B-Instruct": 1000,
    "Qwen/Qwen2.5-7B-Instruct": 100,
}

BASE_DATA_DIR = "/content/drive/MyDrive/Beyond-next-token-probabilities/pre_processed_data"


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ablation_name", type=str, required=True,
                        help="Name of the ablation experiment (e.g. B_no_conv)")
    parser.add_argument("--only_llm", type=str, default=None,
                        help="Run only this LLM (e.g. mistralai/Mistral-7B-Instruct-v0.2)")
    parser.add_argument("--only_dataset", type=str, default=None,
                        help="Run only this dataset (e.g. hotpotqa)")
    known, extra_flags = parser.parse_known_args()

    ablation_name = known.ablation_name
    save_base = f"saved_models_ablation/{ablation_name}"

    run_llms = [known.only_llm] if known.only_llm else LLMS
    run_datasets = [known.only_dataset] if known.only_dataset else DATASETS
    total = len(run_llms) * len(run_datasets) * len(SEEDS)
    done = 0
    failed = 0

    for llm in run_llms:
        topk = TOPK[llm]
        for ds in run_datasets:
            for seed in SEEDS:
                done += 1
                short_name = llm.split("/")[-1]

                # Skip if checkpoint already exists
                import glob
                existing = glob.glob(f"{save_base}/{llm}/{ds}/*_best_model.pth")
                if len(existing) > seed:
                    print(f"\n[{done}/{total}] {ablation_name} | {short_name} | {ds} | seed={seed} -> SKIP (checkpoint exists)")
                    continue

                print(f"\n[{done}/{total}] {ablation_name} | {short_name} | {ds} | seed={seed}")
                print("-" * 60)

                cmd = [
                    sys.executable, "main.py",
                    "--LLM", llm,
                    "--train_dataset", ds,
                    "--test_dataset", f"{ds}_test",
                    "--base_pre_processed_data_dir", BASE_DATA_DIR,
                    "--topk_preprocess", str(topk),
                    "--topk_dim", str(topk),
                    "--hidden_dim", "128",
                    "--num_layers", "2",
                    "--heads", "8",
                    "--dropout", "0.3",
                    "--lr", "1e-4",
                    "--weight_decay", "0.001",
                    "--batch_size", "64",
                    "--seed", str(seed),
                    "--num_epochs", "300",
                    "--patience", "30",
                    "--input_type", "LOS",
                    "--input_output_type", "output",
                    "--rank_encoding", "scale_encoding",
                    "--num_folds", "5",
                    "--fold_to_run", "0",
                    "--num_workers", "4",
                    "--pin_memory", "1",
                    "--best_model_path", save_base,
                ] + extra_flags

                result = subprocess.run(cmd)
                if result.returncode != 0:
                    print(f"  FAILED (exit code {result.returncode})")
                    failed += 1
                else:
                    print(f"  Done.")

    print(f"\n{'=' * 60}")
    print(f"Ablation '{ablation_name}' complete: {done - failed}/{total} succeeded, {failed} failed.")


if __name__ == "__main__":
    main()
