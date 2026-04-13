import torch, os, argparse
from tqdm import tqdm


def combine_llm(base_dir, llm_subpath, datasets):
    """Combine per-sample .pt files into a single combined.pt for each dataset."""
    model_path = os.path.join(base_dir, llm_subpath)
    if not os.path.isdir(model_path):
        print(f"Model path not found: {model_path}, skipping.")
        return

    for ds in datasets:
        ds_path = os.path.join(model_path, ds)
        if not os.path.isdir(ds_path):
            print(f"Not found: {ds}, skipping.")
            continue
        save_path = os.path.join(model_path, ds + "_combined.pt")
        if os.path.exists(save_path):
            print(f"Already exists: {save_path}, skipping.")
            continue
        files = [f for f in os.listdir(ds_path) if f.startswith("label_") and f.endswith(".pt")]
        indices = sorted(int(f.replace("label_", "").replace(".pt", "")) for f in files)
        if not indices:
            print(f"No label files in {ds_path}, skipping.")
            continue
        print(f"{llm_subpath}/{ds}: {len(indices)} samples...")
        # Auto-detect TDS file naming: TDS_topk_output_1000_X.pt or TDS_topk_output_100_X.pt
        tds_prefix = None
        for candidate in ["TDS_topk_output_1000_", "TDS_topk_output_100_"]:
            if os.path.exists(os.path.join(ds_path, f"{candidate}{indices[0]}.pt")):
                tds_prefix = candidate
                break
        if tds_prefix is None:
            print(f"  Cannot find TDS files in {ds_path}, skipping.")
            continue
        print(f"  Using TDS pattern: {tds_prefix}*.pt")

        all_tds, all_atp, all_atp_r, all_labels = [], [], [], []
        skipped = 0
        for i in tqdm(indices):
            try:
                tds = torch.load(os.path.join(ds_path, f"{tds_prefix}{i}.pt"), map_location="cpu", weights_only=False)
                atp = torch.load(os.path.join(ds_path, f"ATP_output_{i}.pt"), map_location="cpu", weights_only=False)
                atp_r = torch.load(os.path.join(ds_path, f"ATP_R_output_{i}.pt"), map_location="cpu", weights_only=False)
                label = torch.load(os.path.join(ds_path, f"label_{i}.pt"), map_location="cpu", weights_only=False)
            except Exception:
                skipped += 1
                continue
            all_tds.append(tds)
            all_atp.append(atp)
            all_atp_r.append(atp_r)
            all_labels.append(label if isinstance(label, torch.Tensor) else torch.tensor(label))
        if skipped:
            print(f"  Skipped {skipped} corrupt files")
        if not all_tds:
            print(f"  No valid samples, skipping {ds}")
            continue
        combined = {
            "tds": torch.stack(all_tds),
            "atp": torch.stack(all_atp),
            "atp_r": torch.stack(all_atp_r),
            "labels": torch.stack(all_labels),
            "indices": indices,
        }
        torch.save(combined, save_path)
        print(f"Saved: {save_path} - {len(indices)} samples, TDS shape: {combined['tds'].shape}")


DATASETS = ["hotpotqa", "hotpotqa_test", "imdb", "imdb_test", "movies", "movies_test",
            "authenhallu", "authenhallu_test"]

# All LLMs we work with
LLMS = [
    "mistralai/Mistral-7B-Instruct-v0.2",
    "meta-llama/Meta-Llama-3-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine per-sample .pt files into combined.pt")
    parser.add_argument("--base_dir", type=str,
                        default="/content/drive/MyDrive/Beyond-next-token-probabilities/pre_processed_data",
                        help="Base directory containing LLM subdirectories")
    parser.add_argument("--llm", type=str, default=None,
                        help="Specific LLM to combine (e.g. 'google/gemma-2-9b-it'). If not set, combines all.")
    args = parser.parse_args()

    if args.llm:
        combine_llm(args.base_dir, args.llm, DATASETS)
    else:
        for llm in LLMS:
            combine_llm(args.base_dir, llm, DATASETS)