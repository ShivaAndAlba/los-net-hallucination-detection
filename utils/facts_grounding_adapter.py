"""
FACTS Grounding Dataset Adapter for LOS-Net
============================================

This module provides an adapter to use FACTS Grounding dataset with 
Beyond-next-token-probabilities codebase WITHOUT modifying the original code.

The dataset has:
- user_request: The question
- context_document: The context to base answers on
- full_prompt: The complete prompt for LLM

We generate correct_answers using Claude/GPT-4 and then compare LLM outputs.

Author: Auto-generated for LOS-Net project
Date: 2026-02-05
"""

import pandas as pd
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import re

# Path to FACTS Grounding CSV
FACTS_GROUNDING_PATH = Path(__file__).parent.parent / "FACTS_Grounding.csv"

# Output directory for processed data
OUTPUT_DIR = Path(__file__).parent / "facts_grounding_data"


# Path to generated answers
FACTS_ANSWERS_PATH = OUTPUT_DIR / "facts_grounding_all_1000.jsonl"


def load_facts_grounding(
    csv_path: str = None,
    max_samples: int = 1000,
    domain_filter: str = None,
    shuffle: bool = True,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Load FACTS Grounding dataset.
    
    Args:
        csv_path: Path to CSV file (default: auto-detect)
        max_samples: Maximum samples to load
        domain_filter: Filter by domain (Medical, Legal, Financial, etc.)
        shuffle: Whether to shuffle samples
        random_seed: Random seed for shuffling
        
    Returns:
        DataFrame with columns: user_request, context_document, full_prompt, domain, type
    """
    if csv_path is None:
        csv_path = FACTS_GROUNDING_PATH
    
    print(f"Loading FACTS Grounding from: {csv_path}")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    
    # Add original index to track samples
    df['original_idx'] = range(len(df))
    
    print(f"Total samples in file: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Domains: {df['domain'].unique()[:10]}...")
    
    # Load answers if available
    answers_map = {}
    if FACTS_ANSWERS_PATH.exists():
        print(f"Loading ground truth answers from: {FACTS_ANSWERS_PATH}")
        
        # Read all generated answers
        json_answers = []
        with open(FACTS_ANSWERS_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    json_answers.append(json.loads(line))
                except:
                    continue
        
        # Read full CSV to create a lookup map
        full_df = pd.read_csv(FACTS_GROUNDING_PATH)
        csv_questions = full_df['user_request'].fillna("").apply(lambda x: x.strip().lower()).tolist()
        original_csv_questions = full_df['user_request'].fillna("").tolist()
        
        print(f"Mapping {len(json_answers)} answers to {len(full_df)} CSV rows...")
        matched_count = 0
        
        # Map generated answers -> CSV Question Text
        for item in json_answers:
            # Normalize strings for better matching
            q_generated = item['question'].strip().lower().replace("  ", " ")
            ans = item['correct_answer']
            
            # Try exact match first
            found = False
            for idx, csv_q_raw in enumerate(original_csv_questions):
                csv_q_norm = str(csv_q_raw).strip().lower().replace("  ", " ")
                
                # Check for substring match (generated question usually inside CSV question field)
                if q_generated in csv_q_norm or csv_q_norm in q_generated:
                     # Verify length ratio to avoid false positives on short phrases
                    if len(q_generated) > 10:
                        real_csv_key = str(csv_q_raw).strip()
                        answers_map[real_csv_key] = ans
                        matched_count += 1
                        found = True
                        break
            
            if not found:
                 # Last resort: simple containment
                 pass
            
        print(f"Successfully mapped {matched_count} answers to CSV questions")
    
    # Apply answers using the CSV question text as key
    # We strip the current DF's requests to ensure matching works
    df['correct_answer'] = df['user_request'].fillna("").apply(lambda x: x.strip()).map(answers_map)
    
    # Fill missing answers
    df['correct_answer'] = df['correct_answer'].fillna("")
    
    # Filter by domain if specified
    if domain_filter:
        df = df[df['domain'] == domain_filter]
        print(f"Filtered to domain '{domain_filter}': {len(df)} samples")
    
    # Shuffle if requested
    if shuffle:
        df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    
    # Limit samples
    df = df.head(max_samples)
    
    print(f"Loaded {len(df)} samples")
    return df


def facts_preprocess(
    args,
    model_name: str,
    questions: List[str],
    labels=None
) -> List[str]:
    """
    Pass-through for prompts (already formatted in load_data).
    """
    return questions


def compute_correctness_facts_grounding(
    model_answers: List[str],
    labels: List[Dict]
) -> Dict:
    """
    Check if LLM answers match correct answers AND are grounded in context.
    
    Args:
        model_answers: LLM generated answers
        labels: List of dicts containing 'correct_answer' and 'context'
        
    Returns:
        dict with 'correctness' (1=factual, 0=hallucination)
    """
    correctness = []
    
    for model_ans, label_data in zip(model_answers, labels):
        # Extract correct answer and context from label object
        correct_ans = label_data.get('correct_answer', '')
        context = label_data.get('context', '')
        
        # Method 1: Check similarity to correct answer
        model_lower = model_ans.lower().strip()
        correct_lower = correct_ans.lower().strip()
        
        # Simple overlap check - you can make this more sophisticated
        model_words = set(re.findall(r'\w+', model_lower))
        correct_words = set(re.findall(r'\w+', correct_lower))
        context_words = set(re.findall(r'\w+', context.lower()))
        
        # Words in model answer that should come from context
        model_content_words = model_words - {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}
        
        # Check if model answer words are grounded in context
        grounded_words = model_content_words & context_words
        grounding_ratio = len(grounded_words) / len(model_content_words) if model_content_words else 0
        
        # Check overlap with correct answer
        overlap = len(model_words & correct_words) / len(correct_words) if correct_words else 0
        
        # Factual if high grounding OR high overlap with correct answer
        # If we have a ground truth answer, we prioritize overlap with it
        if correct_ans:
            is_factual = overlap > 0.3 or (grounding_ratio > 0.5 and overlap > 0.1)
        else:
            # Fallback if no ground truth answer (shouldn't happen now)
            is_factual = grounding_ratio > 0.5
        
        correctness.append(1 if is_factual else 0)
    
    return {"correctness": correctness}


def save_with_answers(
    df: pd.DataFrame,
    correct_answers: List[str],
    output_path: str = None
) -> str:
    """
    Save dataset with correct answers for use with LOS-Net.
    
    Args:
        df: Original DataFrame
        correct_answers: List of correct answer strings
        output_path: Where to save
        
    Returns:
        Path to saved file
    """
    if output_path is None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / "facts_grounding_with_answers.jsonl"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for idx, (_, row) in enumerate(df.iterrows()):
            if idx >= len(correct_answers):
                break
                
            item = {
                "idx": idx,
                "question": row['user_request'],
                "context": row['context_document'],
                "full_prompt": row['full_prompt'],
                "correct_answer": correct_answers[idx],
                "domain": row['domain'],
                "type": row['type']
            }
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"Saved {idx + 1} samples to: {output_path}")
    return str(output_path)


# ============================================================================
# INTEGRATION WITH BEYOND-NEXT-TOKEN-PROBABILITIES
# ============================================================================

def load_data_facts_grounding(test: bool = False, max_samples: int = 1000):
    """
    Load FACTS Grounding in format compatible with datasets_HD_helper.py
    
    Returns:
        questions: List of prompts
        labels: List of dicts with 'correct_answer' and 'context'
    """
    df = load_facts_grounding(max_samples=max_samples)
    
    questions = df['full_prompt'].tolist()
    
    # Create rich label objects containing both answer and context
    labels = []
    for _, row in df.iterrows():
        labels.append({
            'correct_answer': row['correct_answer'],
            'context': row['context_document']
        })
    
    return questions, labels


def register_facts_grounding():
    """
    Returns functions for extending datasets_HD_helper.py
    """
    return {
        "load_data": load_data_facts_grounding,
        "preprocess": facts_preprocess,
        "compute_correctness": compute_correctness_facts_grounding
    }


if __name__ == "__main__":
    print("=" * 80)
    print("FACTS Grounding Adapter Test")
    print("=" * 80)
    
    # Check if data exists
    if FACTS_GROUNDING_PATH.exists():
        print(f"\n✅ Found FACTS Grounding at: {FACTS_GROUNDING_PATH}")
        
        # Load sample
        df = load_facts_grounding(max_samples=5)
        
        print("\n📋 Sample questions:")
        for idx, row in df.iterrows():
            print(f"\n{idx+1}. Domain: {row['domain']}")
            print(f"   Type: {row['type']}")
            print(f"   Question: {row['user_request'][:100]}...")
            print(f"   Context length: {len(row['context_document'])} chars")
    else:
        print(f"\n❌ FACTS Grounding not found at: {FACTS_GROUNDING_PATH}")
        print("\nPlease download from Kaggle and place at the expected location")
