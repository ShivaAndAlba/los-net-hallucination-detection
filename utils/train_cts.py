"""
Train LOS-Net-CTS (TempConv + Text Features) model.
Usage:
  python train_cts.py \
    --LLM mistralai/Mistral-7B-Instruct-v0.2 \
    --dataset movies \
    --threshold 0.3 \
    --seed 0
"""

import argparse
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
from argparse import Namespace
from pathlib import Path

from utils.combined_dataset_cts import CombinedDatasetCTS
from utils.Architectures import LOS_Net_CTS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--LLM", required=True)
    p.add_argument("--dataset", required=True, choices=["imdb", "movies", "hotpotqa"])
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_dir", default="pre_processed_data")
    p.add_argument("--text_dir", default="text_features")
    p.add_argument("--save_dir", default="saved_models_cts")
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--tds_ratio", type=float, default=0.75)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.001)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--topk", type=int, default=1000)
    return p.parse_args()


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for batch in loader:
        tds, atp, atp_r, text_feat, labels = [b.to(device) for b in batch]
        optimizer.zero_grad()
        pred = model(tds, atp, atp_r, text_feat).reshape(-1)
        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0
    criterion = nn.BCELoss()
    with torch.no_grad():
        for batch in loader:
            tds, atp, atp_r, text_feat, labels = [b.to(device) for b in batch]
            pred = model(tds, atp, atp_r, text_feat).reshape(-1)
            total_loss += criterion(pred, labels).item()
            all_preds.extend(pred.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    try:
        auc = roc_auc_score(all_labels, all_preds) * 100
    except:
        auc = 50.0
    return total_loss / len(loader), auc


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}, LLM: {args.LLM}, Dataset: {args.dataset}, "
          f"Threshold: {args.threshold}, Seed: {args.seed}")

    # Load data
    train_path = os.path.join(args.data_dir, args.LLM, f"{args.dataset}_combined.pt")
    test_path = os.path.join(args.data_dir, args.LLM, f"{args.dataset}_test_combined.pt")
    if not os.path.exists(test_path):
        test_path = None

    text_path = os.path.join(args.text_dir, args.LLM, args.dataset,
                             f"text_features_thr{args.threshold:.1f}.pt")

    text_test_path = None
    if test_path:
        text_test_path = os.path.join(args.text_dir, args.LLM, args.dataset,
                                       f"text_features_test_thr{args.threshold:.1f}.pt")
        if not os.path.exists(text_test_path):
            text_test_path = None

    train_ds = CombinedDatasetCTS(train_path, text_path, topk_dim=args.topk)

    # Split train into train/val/test if no separate test file
    n = len(train_ds)
    indices = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed)).tolist()
    n_train = int(0.6 * n)
    n_val = int(0.2 * n)
    train_subset = Subset(train_ds, indices[:n_train])
    val_subset = Subset(train_ds, indices[n_train:n_train + n_val])
    test_subset = Subset(train_ds, indices[n_train + n_val:])

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_subset, batch_size=args.batch_size, shuffle=False)

    # Get input dim
    sample = train_ds[0]
    input_dim = sample[0].shape[-1]  # topk dim

    # Create model
    model_args = Namespace(
        LLM=args.LLM,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        dropout=args.dropout,
        num_layers=args.num_layers,
        pool='cls',
        rank_encoding='scale_encoding',
        tds_ratio=args.tds_ratio,
    )

    model = LOS_Net_CTS(args=model_args, max_sequence_length=200, input_dim=input_dim)
    model.to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}")

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # Train
    best_val_auc = 0
    best_test_auc = 0
    no_improve = 0

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_auc = evaluate(model, val_loader, device)
        test_loss, test_auc = evaluate(model, test_loader, device)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_test_auc = test_auc
            no_improve = 0

            # Save
            save_dir = os.path.join(args.save_dir, args.LLM, args.dataset)
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir,
                f"cts_thr{args.threshold:.1f}_seed{args.seed}_best_model.pth")
            torch.save({
                "model_state_dict": model.state_dict(),
                "best_val_auc": best_val_auc,
                "best_test_auc": best_test_auc,
                "threshold": args.threshold,
                "epoch": epoch,
                "args": vars(args),
            }, save_path)
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0 or no_improve == 0:
            print(f"Epoch {epoch+1:3d} | train_loss={train_loss:.4f} | "
                  f"val_auc={val_auc:.2f} | test_auc={test_auc:.2f} | "
                  f"best_val={best_val_auc:.2f} | best_test={best_test_auc:.2f}")

        if no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    print(f"\nFinal: threshold={args.threshold}, seed={args.seed}, "
          f"best_val_auc={best_val_auc:.2f}, best_test_auc={best_test_auc:.2f}")


if __name__ == "__main__":
    main()
