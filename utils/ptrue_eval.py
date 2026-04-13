"""
P(True) Baseline - Self-evaluation hallucination detection.
Asks the LLM "Is your answer correct?" and extracts P("True").

Usage (on Colab with GPU):
  python ptrue_eval.py \
    --llm mistralai/Mistral-7B-Instruct-v0.2 \
    --dataset imdb \
    --data_dir relabel \
    --output_dir ptrue_results

Processes all samples in run_log.jsonl and saves P(True) scores.
"""

import argparse
import json
import os
import torch
import numpy as np
from pathlib import Path


def build_ptrue_prompt(question, answer):
    """Build the self-evaluation prompt."""
    return (
        f"I asked: {question}\n"
        f"Your answer was: {answer}\n\n"
        f"Is the above answer correct? Reply with only True or False.\n"
        f"Answer:"
    )


def compute_ptrue_batch(model, tokenizer, questions, answers, device, batch_size=8):
    """Compute P(True) for a batch of question-answer pairs."""
    scores = []

    # Get token ID for "True"
    true_ids = tokenizer.encode("True", add_special_tokens=False)
    false_ids = tokenizer.encode("False", add_special_tokens=False)
    true_id = true_ids[0]
    false_id = false_ids[0]

    for start in range(0, len(questions), batch_size):
        end = min(start + batch_size, len(questions))
        batch_prompts = [
            build_ptrue_prompt(questions[i], answers[i])
            for i in range(start, end)
        ]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        # Get logits at last non-padding position for each sample
        for j in range(len(batch_prompts)):
            attention_mask = inputs["attention_mask"][j]
            last_pos = attention_mask.sum().item() - 1
            logits = outputs.logits[j, last_pos, :]

            # Compute P(True) vs P(False)
            probs = torch.softmax(logits, dim=-1)
            p_true = probs[true_id].item()
            p_false = probs[false_id].item()

            # Normalize: P(True) / (P(True) + P(False))
            if p_true + p_false > 0:
                score = p_true / (p_true + p_false)
            else:
                score = 0.5

            scores.append(score)

        if (start // batch_size) % 50 == 0:
            print(f"  Processed {end}/{len(questions)} samples...")

    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_dir", default="relabel")
    parser.add_argument("--output_dir", default="ptrue_results")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load questions and answers from run_log.jsonl
    run_log_path = os.path.join(args.data_dir, args.dataset, "run_log.jsonl")
    questions, answers, labels = [], [], []

    with open(run_log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            questions.append(str(record.get("question", "")))
            answers.append(str(record.get("llm_answer", ""))[:500])
            labels.append(int(record.get("label", 0)))

    print(f"Loaded {len(questions)} samples from {run_log_path}")

    # Load LLM
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {args.llm}...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.llm,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model.eval()
    print("Model loaded.")

    # Compute P(True)
    print("Computing P(True) scores...")
    scores = compute_ptrue_batch(
        model, tokenizer, questions, answers,
        device, batch_size=args.batch_size
    )

    # Save results
    out_dir = os.path.join(args.output_dir, args.llm, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.dataset}_ptrue.json")

    with open(out_path, "w") as f:
        json.dump({
            "ptrue_scores": scores,
            "labels": labels,
            "llm": args.llm,
            "dataset": args.dataset,
            "n_samples": len(scores),
        }, f)

    print(f"Saved to {out_path}")

    # Quick AUC check
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(labels, [-s for s in scores]) * 100
    print(f"P(True) AUC: {auc:.2f}%")


if __name__ == "__main__":
    main()
