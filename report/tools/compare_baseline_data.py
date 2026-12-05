#!/usr/bin/env python3
"""
Diagnostic script for Item 1:
Compare rgb_resolved in the 200 few-shot baseline test rows
with the canonical audit CSV mapping for the same source rows.
Also explain why 25,092 rows map to 480 RGB files in the baseline resolver
vs 738 pairs in the audit.
"""

import pandas as pd
from pathlib import Path

def main():
    base = Path(__file__).parent.parent.parent

    # 1. Load audit CSV
    audit_csv = base / "facts" / "dataset" / "dataset_stats.md"
    # Or find source_to_kaggle_pair_audit.csv in models/
    audit_files = list(base.glob("**/source_to_kaggle_pair_audit.csv"))
    if not audit_files:
        print("Audit CSV file not found directly on disk, checking facts/nb/")
    else:
        audit_path = audit_files[0]
        print(f"Loading audit CSV from {audit_path}")
        audit_df = pd.read_csv(audit_path)
        print(f"Audit CSV rows: {len(audit_df)}")
        print(f"Audit columns: {list(audit_df.columns)}")

    # 2. Load baseline predictions
    baseline_pred = base / "models" / "firevlm_frozen_shot_benchmark_qwen25vl_3b" / "all_shots_test_predictions.csv"
    if baseline_pred.exists():
        base_df = pd.read_csv(baseline_pred)
        print(f"Baseline predictions rows: {len(base_df)}")
        print(f"Baseline columns: {list(base_df.columns)}")
        # Filter for shot 0 to get the 200 unique test queries
        zero_df = base_df[base_df["num_shots"] == 0].copy()
        print(f"Zero-shot unique query rows: {len(zero_df)}")
        print(f"Sample query: {zero_df[['query_id', 'question', 'target']].iloc[0].to_dict()}")

    # 3. Check test_predictions.csv from one LoRA run to compare test queries
    lora_pred = base / "models" / "firevlm_lora_balanced_qkvo_r16" / "test_predictions.csv"
    if lora_pred.exists():
        ldf = pd.read_csv(lora_pred)
        print(f"LoRA test_predictions rows: {len(ldf)}")
        print(f"LoRA columns: {list(ldf.columns)}")

if __name__ == "__main__":
    main()
