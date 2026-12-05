#!/usr/bin/env python3
"""
Diagnostic script for Item 1:
Detailed query-by-query comparison of 200 baseline test queries vs audit mapping.
"""

import json
import pandas as pd
from pathlib import Path

def main():
    base = Path(__file__).parent.parent.parent

    # 1. Load audit CSV
    audit_files = list(base.glob("**/source_to_kaggle_pair_audit.csv"))
    audit_df = pd.read_csv(audit_files[0])
    # Build dictionary from (source_class, source_filename) -> canonical_stem
    # Or source_image_key -> canonical_stem
    audit_map = {}
    for _, r in audit_df.iterrows():
        # source_filename is like '0001.jpg'
        # source_image_key is 'Sycan 2A|Fire|0001.jpg'
        audit_map[(r['source_class'], r['source_filename'])] = r['canonical_stem']

    # 2. Load baseline predictions
    baseline_pred = base / "models" / "firevlm_frozen_shot_benchmark_qwen25vl_3b" / "all_shots_test_predictions.csv"
    base_df = pd.read_csv(baseline_pred)
    zero_df = base_df[base_df["num_shots"] == 0].copy()

    # Load raw annotations to trace query_id/question back to source_path if possible
    # Let's inspect test_manifest.jsonl from fine-tuning
    test_manifest_files = list(base.glob("**/test_manifest.jsonl"))
    fine_test_df = pd.read_json(test_manifest_files[0], lines=True)

    print(f"Fine-tuning test manifest rows: {len(fine_test_df)}")
    print(f"Fine-tuning test unique canonical stems: {fine_test_df['canonical_stem'].nunique()}")

    # Check how many baseline questions match fine-tuning test questions
    base_questions = set(zero_df['question'])
    fine_questions = set(fine_test_df['question'])
    print(f"Unique questions in baseline 200: {len(base_questions)}")
    print(f"Intersection of questions: {len(base_questions & fine_questions)}")

    # Check questions + target
    base_pairs = set(zip(zero_df['question'], zero_df['target']))
    fine_pairs = set(zip(fine_test_df['question'], fine_test_df['answer']))
    print(f"Question-target pairs in baseline: {len(base_pairs)}")
    print(f"Overlap with fine-tuning test set question-target: {len(base_pairs & fine_pairs)}")

if __name__ == "__main__":
    main()
