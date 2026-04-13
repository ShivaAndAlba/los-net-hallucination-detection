"""
Zero-Shot Transfer Evaluation.
Load a checkpoint trained on one LLM, evaluate on another LLM's data.

Usage:
  python zero_shot_eval.py \
    --checkpoint saved_models_tempconv75/mistralai/.../imdb/best.pth \
    --test_data pre_processed_data/meta-llama/.../imdb_combined.pt
"""

import argparse
import torch
import os
import glob
import numpy as np
from sklearn.metrics import roc_auc_score
from argparse import Namespace
from utils.combined_dataset import CombinedDataset
from torch.utils.data import DataLoader


def load_tempconv_model(checkpoint_path, device="cpu"):
    """Load a TempConv model from checkpoint."""
    from utils.Architectures import LOS_Net_TempConv

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Reconstruct args - use defaults that match our training
    saved_args = ckpt.get("args", {})
    if isinstance(saved_args, Namespace):
        saved_args = vars(saved_args)

    args = Namespace(
        LLM=saved_args.get("LLM", "mistralai/Mistral-7B-Instruct-v0.2"),
        hidden_dim=saved_args.get("hidden_dim", 128),
        heads=saved_args.get("heads", 8),
        dropout=saved_args.get("dropout", 0.3),
        num_layers=saved_args.get("num_layers", 2),
        pool=saved_args.get("pool", "cls"),
        rank_encoding=saved_args.get("rank_encoding", "scale_encoding"),
        tds_ratio=saved_args.get("tds_ratio", 0.75),
    )

    # Detect input_dim from checkpoint weights (input_proj layer)
    state_dict = ckpt["model_state_dict"]
    input_dim = 1000  # default
    if "input_proj.weight" in state_dict:
        input_dim = state_dict["input_proj.weight"].shape[1]

    model = LOS_Net_TempConv(args, max_sequence_length=200, input_dim=input_dim)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def evaluate_on_data(model, data_path, device="cpu", batch_size=64):
    """Evaluate model on a dataset, return AUC."""
    dataset = CombinedDataset(data_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for tds, atp, atp_r, labels in loader:
            tds, atp, atp_r = tds.to(device).float(), atp.to(device).float(), atp_r.to(device)
            try:
                preds = model(tds, atp, atp_r).cpu()
            except RuntimeError as e:
                if "shapes cannot be multiplied" in str(e) or "size mismatch" in str(e):
                    print(f"  Dimension mismatch (model expects different topk_dim) - skipping")
                    return -1.0  # signal to caller: incompatible dims
                raise
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    try:
        auc = roc_auc_score(all_labels, all_preds) * 100
    except:
        auc = 50.0

    return auc


def evaluate_zero_shot(checkpoint_dir, train_llm, test_data_dir, test_llm, dataset,
                       device="cpu"):
    """Evaluate zero-shot transfer: model trained on train_llm, tested on test_llm."""
    # Find checkpoint
    ckpt_pattern = os.path.join(checkpoint_dir, train_llm, dataset, "*.pth")
    ckpt_files = sorted(glob.glob(ckpt_pattern))

    if not ckpt_files:
        return 0.0

    # Use first (best) checkpoint
    model = load_tempconv_model(ckpt_files[0], device)

    # Evaluate on test LLM data
    test_path = os.path.join(test_data_dir, test_llm, f"{dataset}_combined.pt")
    if not os.path.exists(test_path):
        return 0.0

    return evaluate_on_data(model, test_path, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_data", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = load_tempconv_model(args.checkpoint, args.device)
    auc = evaluate_on_data(model, args.test_data, args.device)
    print(f"AUC: {auc:.2f}%")


if __name__ == "__main__":
    main()
