"""
Convert AuthenHallu dataset to our run_log.jsonl format in batches.

Usage:
  python prepare_authenhallu.py --output_dir relabel/authenhallu --batch_size 1000

Downloads from HuggingFace (Yujie-AI/AuthenHallu) and converts to:
  relabel/authenhallu/run_log_batch000.jsonl
  relabel/authenhallu/run_log_batch001.jsonl
  ...

Each line: {"index", "question", "expected_answer", "llm_answer", "label", "label_verify"}
"""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="relabel/authenhallu")
    parser.add_argument("--batch_size", type=int, default=1000)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load AuthenHallu from HuggingFace
    print("Loading AuthenHallu dataset...")
    try:
        from datasets import load_dataset
        ds = load_dataset("Yujie-AI/AuthenHallu")
    except Exception as e:
        # Fallback: try loading from local JSON
        print(f"HuggingFace load failed: {e}")
        print("Trying local AuthenHallu.json...")
        with open("AuthenHallu.json", "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        ds = {"train": raw_data}

    # Convert to our format
    records = []
    idx = 0

    # Handle different possible data structures
    data = ds["train"] if "train" in ds else ds
    if isinstance(data, dict):
        data = [data]

    for item in data:
        # AuthenHallu has conversation_id, query-response pairs with hallucination labels
        # Adapt field names based on actual dataset structure
        if isinstance(item, dict):
            # Try to extract query-response pairs
            query = item.get("query", item.get("question", item.get("prompt", "")))
            response = item.get("response", item.get("answer", item.get("llm_answer", "")))
            label = item.get("label", item.get("occurrence1", 0))

            # Convert label to binary (1=hallucination, 0=correct)
            if isinstance(label, str):
                label = 1 if label.lower() in ["hallucination", "yes", "true", "1"] else 0
            else:
                label = int(label) if label else 0

            record = {
                "index": idx,
                "question": str(query),
                "expected_answer": "",
                "llm_answer": str(response),
                "label": label,
                "label_verify": "NA",
                "source": "AuthenHallu",
            }
            records.append(record)
            idx += 1

    print(f"Converted {len(records)} samples")
    print(f"Hallucination rate: {sum(r['label'] for r in records)}/{len(records)} "
          f"= {sum(r['label'] for r in records)/max(len(records),1)*100:.1f}%")

    # Save in batches
    batch_num = 0
    for start in range(0, len(records), args.batch_size):
        end = min(start + args.batch_size, len(records))
        batch = records[start:end]

        out_path = os.path.join(args.output_dir, f"run_log_batch{batch_num:03d}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for r in batch:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(f"  Saved {len(batch)} samples to {out_path}")
        batch_num += 1

    # Also save a single combined run_log.jsonl for convenience
    combined_path = os.path.join(args.output_dir, "run_log.jsonl")
    with open(combined_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Combined: {combined_path} ({len(records)} samples)")

    print("Done!")


if __name__ == "__main__":
    main()
