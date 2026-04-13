import os
import torch
from pathlib import Path


def check_if_processed(LLM: str, dataset_name: str, idx: int, base_dir: str = "./data") -> bool:
    """
    Check if a sample has already been processed (files exist).

    Args:
        LLM (str): Name of the language model.
        dataset_name (str): Name of the dataset.
        idx (int): Index of the sample.
        base_dir (str): Base directory for data.

    Returns:
        bool: True if both label and probs_output files exist.
    """
    save_dir = Path(base_dir) / LLM / dataset_name
    label_file = save_dir / f'label_{idx}.pt'
    probs_file = save_dir / f'probs_output_{idx}.pt'
    return label_file.exists() and probs_file.exists()


def save_raw_data(
    LLM: str,
    dataset_name: str,
    idx: int,
    label: torch.Tensor,
    probs_input: torch.Tensor = None,
    probs_output: torch.Tensor = None,
    base_dir: str = "./data",
    output_token_ids: torch.Tensor = None,
    hidden_last: torch.Tensor = None,
    meta: dict = None,
):
    """
    Save model results (PyTorch tensors) and labels to a specified directory structure.

    Saves the original files (probs_output, label) for backward compatibility,
    plus additional signals when provided:
        output_ids_{idx}.pt   — generated token IDs  [N] int64
        hidden_last_{idx}.pt  — last-layer hidden states [N, hidden_dim] float16
        meta_{idx}.pt         — dict with timing, prompt_len, seq_len, etc.

    Args:
        LLM (str): Name of the language model.
        dataset_name (str): Name of the dataset.
        probs_input (torch.Tensor): Input probabilities tensor to save.
        probs_output (torch.Tensor): Output probabilities tensor to save.
        label (torch.Tensor): Label data to save.
        idx (int): Index of the sample, used for file naming.
        base_dir (str, optional): Base directory for saving results (default: './data').
        output_token_ids (torch.Tensor): Generated token IDs [N].
        hidden_last (torch.Tensor): Last-layer hidden states [N, hidden_dim].
        meta (dict): Metadata dict (timing, prompt_len, seq_len, etc.).
    """

    # Construct save directory path
    save_dir = Path(base_dir) / LLM / dataset_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Function to save tensor safely
    def save_tensor(tensor, filename):
        if tensor is not None:
            try:
                torch.save(tensor, save_dir / filename)
                # print(f"Saved: {filename}")
            except Exception as e:
                print(f"Error saving {filename}: {e}")

    # Save label
    save_tensor(label, f'label_{idx}.pt')

    # Save probability tensors
    save_tensor(probs_input, f'probs_input_{idx}.pt')
    save_tensor(probs_output, f'probs_output_{idx}.pt')

    # --- Additional signals ---
    save_tensor(output_token_ids, f'output_ids_{idx}.pt')
    save_tensor(hidden_last, f'hidden_last_{idx}.pt')
    if meta is not None:
        try:
            torch.save(meta, save_dir / f'meta_{idx}.pt')
        except Exception as e:
            print(f"Error saving meta_{idx}.pt: {e}")

