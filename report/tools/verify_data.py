#!/usr/bin/env python3
"""
Verification script:
1. Verify validation loss values and epoch indexing across all Qwen2-1.5B runs.
2. Check the identical 0.1209 validation losses in metrics_table.csv.
3. Compute per-category accuracy from test_predictions.csv across all runs.
4. Verify assertions present in code for Chapter 6.
"""

import csv
import glob
from pathlib import Path

def main():
    base = Path(__file__).parent.parent.parent

    print("=== 1. Checking identical 0.1209 validation loss values ===")
    metrics_csv = base / "facts" / "metrics" / "metrics_table.csv"
    with open(metrics_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            run = row["run"]
            val_loss = row.get("history_min.val_loss", "")
            if "0.120" in val_loss or "0.121" in val_loss:
                print(f"  {run}: history_min.val_loss = {val_loss}")

    # Check exact float in history files
    h_qv_r8 = base / "facts" / "metrics" / "history" / "firevlm_qwen2_1_5b_lora_efficient_qv_r8.csv"
    h_all_r16 = base / "facts" / "metrics" / "history" / "firevlm_qwen2_1_5b_lora_high_capacity_all_linear_r16.csv"

    if h_qv_r8.exists():
        with open(h_qv_r8, "r") as f:
            for line in f:
                if "0.120" in line:
                    print(f"  [history qv_r8] {line.strip()}")
    if h_all_r16.exists():
        with open(h_all_r16, "r") as f:
            for line in f:
                if "0.120" in line:
                    print(f"  [history all_r16] {line.strip()}")

    print("\n=== 2. Epoch indexing and Best Epochs across Qwen2 runs ===")
    history_files = sorted(glob.glob(str(base / "facts" / "metrics" / "history" / "firevlm_qwen2*.csv")))
    for hf in history_files:
        run_name = Path(hf).stem
        with open(hf, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            min_loss = 1e9
            best_epoch = None
            total_epochs = len(rows)
            for r in rows:
                vl = float(r["val_loss"])
                ep = int(r["epoch"])
                if vl < min_loss:
                    min_loss = vl
                    best_epoch = ep
            print(f"  {run_name}: total={total_epochs}, best_epoch={best_epoch}, min_val_loss={min_loss:.6f}")

    print("\n=== 3. Per-category accuracy across all runs with test_predictions.csv ===")
    pred_files = sorted(glob.glob(str(base / "models" / "*" / "test_predictions.csv")))
    if not pred_files:
        # Check if there are prediction files anywhere in the repo
        pred_files = sorted(glob.glob(str(base / "**" / "test_predictions.csv"), recursive=True))

    print(f"Found {len(pred_files)} test_predictions.csv files:")
    category_results = {}
    for pf in pred_files:
        run_name = Path(pf).parent.name
        with open(pf, "r") as f:
            reader = csv.DictReader(f)
            cats = {}
            for row in reader:
                cat = row["category"]
                em = float(row["exact_match"])
                if cat not in cats:
                    cats[cat] = []
                cats[cat].append(em)

            category_results[run_name] = {c: sum(vals)/len(vals)*100 for c, vals in cats.items()}
            print(f"\n  Run: {run_name} (samples={sum(len(v) for v in cats.values())})")
            for c in sorted(category_results[run_name].keys()):
                print(f"    {c}: {category_results[run_name][c]:.2f}% (n={len(cats[c])})")

if __name__ == "__main__":
    main()
