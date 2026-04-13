"""
Extract deployable text features for CTS-Temporal model.
Computes 5 semantic features per sample using sentence-transformers:
  f2:  cosine(response, question)
  f4:  response word count (will be standardized at train time)
  f22: min sentence-question cosine
  f23: variance of sentence-question cosines
  f24: fraction of sentences below similarity threshold

Usage:
  python extract_text_features.py --dataset movies --llm mistralai/Mistral-7B-Instruct-v0.2
  python extract_text_features.py --dataset movies --llm mistralai/Mistral-7B-Instruct-v0.2 --threshold 0.3

Sweeps threshold from 0.1 to 0.5 in steps of 0.1 if --sweep is passed:
  python extract_text_features.py --dataset movies --llm mistralai/Mistral-7B-Instruct-v0.2 --sweep
"""

import argparse
import json
import os
import numpy as np
import torch
from pathlib import Path


def load_questions_and_responses(dataset_name, data_dir, llm_path):
    """Load questions and LLM responses from run_log.jsonl (relabeling output).

    Falls back to raw label_*.pt files if run_log not found.
    """
    # Try run_log.jsonl first (has question + llm_answer for every sample)
    run_log_path = os.path.join(data_dir, dataset_name, "run_log.jsonl")
    if os.path.exists(run_log_path):
        questions = []
        responses = []
        with open(run_log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                questions.append(str(record.get("question", "")))
                responses.append(str(record.get("llm_answer", "")))
        print(f"Loaded {len(questions)} samples from {run_log_path}")
        return questions, responses

    # Fallback: try raw label_*.pt files
    raw_dir = os.path.join(data_dir, llm_path, dataset_name)
    questions = []
    responses = []

    for i in range(10000):
        label_path = os.path.join(raw_dir, f"label_{i}.pt")
        if not os.path.exists(label_path):
            break
        label_data = torch.load(label_path, map_location="cpu", weights_only=False)
        if isinstance(label_data, dict):
            q = label_data.get("question", label_data.get("prompt", ""))
            r = label_data.get("response", label_data.get("generated_text", ""))
        else:
            q, r = "", ""
        questions.append(str(q))
        responses.append(str(r))

    return questions, responses


def compute_text_features(questions, responses, threshold=0.3, batch_size=128):
    """Compute the 5 text features for all samples."""
    from sentence_transformers import SentenceTransformer
    import spacy

    print(f"Loading sentence-transformers model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print(f"Loading spaCy...")
    nlp = spacy.load("en_core_web_sm")

    n = len(questions)
    print(f"Encoding {n} questions and responses...")

    # Batch encode questions and responses
    e_ques = model.encode(questions, batch_size=batch_size,
                          normalize_embeddings=True, show_progress_bar=True)
    e_resp = model.encode(responses, batch_size=batch_size,
                          normalize_embeddings=True, show_progress_bar=True)

    # Sentence-split all responses
    print("Splitting responses into sentences...")
    all_sents = []
    offsets = [0]
    for resp in responses:
        doc = nlp(resp[:2000])
        sents = [s.text.strip() for s in doc.sents if len(s.text.strip()) > 3]
        if not sents:
            sents = [resp[:500] if resp else "empty"]
        all_sents.extend(sents)
        offsets.append(len(all_sents))

    print(f"Encoding {len(all_sents)} sentences...")
    e_sents = model.encode(all_sents, batch_size=batch_size,
                           normalize_embeddings=True, show_progress_bar=True)

    # Compute features
    print(f"Computing features (threshold={threshold})...")
    features = np.zeros((n, 5), dtype=np.float32)

    for i in range(n):
        s0, s1 = offsets[i], offsets[i + 1]

        # f2: cosine(response, question)
        f2 = float(e_resp[i] @ e_ques[i])

        # f4: word count
        f4 = float(len(responses[i].split()))

        # Sentence-level cosines
        if s1 > s0:
            sims = e_sents[s0:s1] @ e_ques[i]
        else:
            sims = np.array([0.0])

        # f22: min sentence cosine
        f22 = float(np.min(sims))

        # f23: variance of sentence cosines
        f23 = float(np.var(sims))

        # f24: fraction below threshold
        f24 = float(np.mean(sims < threshold))

        features[i] = [f2, f4, f22, f23, f24]

    return features, e_sents, offsets, e_ques


def compute_f24_for_threshold(e_sents, offsets, e_ques, threshold):
    """Recompute only f24 for a different threshold (fast - no re-encoding)."""
    n = len(offsets) - 1
    f24_values = np.zeros(n, dtype=np.float32)
    for i in range(n):
        s0, s1 = offsets[i], offsets[i + 1]
        if s1 > s0:
            sims = e_sents[s0:s1] @ e_ques[i]
            f24_values[i] = float(np.mean(sims < threshold))
    return f24_values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["imdb", "movies", "hotpotqa"])
    parser.add_argument("--llm", required=True)
    parser.add_argument("--data_dir", default="relabel")
    parser.add_argument("--raw_dir", default="raw_data")
    parser.add_argument("--out_dir", default="text_features")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--sweep", action="store_true",
                        help="Sweep threshold from 0.1 to 0.5 in steps of 0.1")
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    # Load text data from run_log.jsonl (relabel dir) or raw label files
    questions, responses = load_questions_and_responses(
        args.dataset, args.data_dir, args.llm
    )

    if not questions:
        print(f"No data found in {args.data_dir}/{args.dataset}/run_log.jsonl")
        print(f"or {args.raw_dir}/{args.llm}/{args.dataset}/label_*.pt")
        return

    print(f"Loaded {len(questions)} samples")

    # Compute features (encodes everything once)
    features, e_sents, offsets, e_ques = compute_text_features(
        questions, responses, threshold=args.threshold, batch_size=args.batch_size
    )

    # Save
    out_dir = os.path.join(args.out_dir, args.llm, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    if args.sweep:
        # Sweep thresholds 0.1 to 0.5
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
        for thr in thresholds:
            feat_copy = features.copy()
            feat_copy[:, 4] = compute_f24_for_threshold(e_sents, offsets, e_ques, thr)

            out_path = os.path.join(out_dir, f"text_features_thr{thr:.1f}.pt")
            torch.save({
                "text_features": torch.tensor(feat_copy),
                "threshold": thr,
                "feature_names": ["f2_cosine_resp_ques", "f4_word_count",
                                  "f22_min_sent_cosine", "f23_var_sent_cosine",
                                  "f24_frac_below_thr"],
            }, out_path)
            print(f"  Saved: {out_path} (threshold={thr})")
    else:
        out_path = os.path.join(out_dir, f"text_features_thr{args.threshold:.1f}.pt")
        torch.save({
            "text_features": torch.tensor(features),
            "threshold": args.threshold,
            "feature_names": ["f2_cosine_resp_ques", "f4_word_count",
                              "f22_min_sent_cosine", "f23_var_sent_cosine",
                              "f24_frac_below_thr"],
        }, out_path)
        print(f"Saved: {out_path}")

    print("Done!")


if __name__ == "__main__":
    main()
