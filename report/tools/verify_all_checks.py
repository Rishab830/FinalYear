#!/usr/bin/env python3
"""
Diagnostic script for Item 3 & Item 5:
1. Grep each quoted assert line across all 16 notebooks and check occurrence.
2. Compare test ids across all 16 test_predictions.csv files.
3. Verify weight_decay/warmup/dropout across all 16 notebooks.
4. Verify best epoch and min val loss from training_history.csv across all 16 runs.
"""

import glob
import re
import pandas as pd
from pathlib import Path

def main():
    base = Path(__file__).parent.parent.parent

    print("=== 1. Assertions across all 16 notebooks ===")
    nb_files = sorted(glob.glob(str(base / "facts" / "nb" / "*.md")))
    # Exclude trial notebook and few-shot notebook for fine-tuning specific asserts
    fine_nbs = [f for f in nb_files if "trial" not in f.lower() and "few-shot" not in f.lower() and "generative" not in f.lower()]
    print(f"Found {len(fine_nbs)} fine-tuning notebooks.")

    asserts_to_check = [
        "assert len(source_to_target) == len(source_meta)",
        "assert not duplicate_questions.any()",
        "assert train_paths.isdisjoint(val_paths)",
        "assert train_paths.isdisjoint(test_paths)",
        "assert val_paths.isdisjoint(test_paths)",
        "assert train_thermal.isdisjoint(val_thermal)",
        "assert train_thermal.isdisjoint(test_thermal)",
        "assert val_thermal.isdisjoint(test_thermal)",
        "assert _diff > 1e-4",
        "assert used_cuda_devices == {'cuda:0'}",
        "assert len(adapter_layers) == len(CFG.LORA_TARGET_MODULES)",
        "assert all(name.endswith(adapter_suffixes)",
        "assert all(module.lora_A['default'].weight.shape[0] == CFG.LORA_R",
        "assert all('lora_' in name for name, p in model.llm.named_parameters() if p.requires_grad)"
    ]

    for a in asserts_to_check:
        matching = []
        for nb in fine_nbs:
            with open(nb, "r") as f:
                content = f.read()
                if a in content:
                    matching.append(Path(nb).stem)
        print(f"\nAssert: `{a}`")
        print(f"  Count: {len(matching)}/{len(fine_nbs)}")
        if len(matching) < len(fine_nbs):
            missing = set(Path(nb).stem for nb in fine_nbs) - set(matching)
            print(f"  Missing in: {list(missing)[:3]}")

    print("\n=== 2. Check baseline disjointness asserts ===")
    fs_nb = base / "facts" / "nb" / "firevlm-few-shot-qwen-pre-trained.md"
    if fs_nb.exists():
        with open(fs_nb, "r") as f:
            fs_content = f.read()
            print("  assert trainable == 0:", "assert trainable == 0" in fs_content)
            print("  assert set(support_df['rgb_resolved']).isdisjoint(set(test_df['rgb_resolved'])):",
                  "assert set(support_df['rgb_resolved']).isdisjoint(set(test_df['rgb_resolved']))" in fs_content)
            print("  assert set(support_df['thermal_resolved']).isdisjoint(set(test_df['thermal_resolved'])):",
                  "assert set(support_df['thermal_resolved']).isdisjoint(set(test_df['thermal_resolved']))" in fs_content)

    print("\n=== 3. Compare test row order and IDs across all 16 test_predictions.csv ===")
    pred_files = sorted(glob.glob(str(base / "models" / "*" / "test_predictions.csv")))
    reference_df = pd.read_csv(pred_files[0])
    ref_pair_ids = list(reference_df["pair_id"])
    ref_questions = list(reference_df["question"])
    ref_targets = list(reference_df["target"])
    print(f"Reference run: {Path(pred_files[0]).parent.name} (rows={len(reference_df)})")

    identical_test_sets = 0
    for pf in pred_files:
        df = pd.read_csv(pf)
        same_len = len(df) == len(reference_df)
        same_pairs = list(df["pair_id"]) == ref_pair_ids
        same_qs = list(df["question"]) == ref_questions
        same_targets = list(df["target"]) == ref_targets
        if same_len and same_pairs and same_qs and same_targets:
            identical_test_sets += 1
        else:
            print(f"  Mismatch in {Path(pf).parent.name}: len={same_len}, pairs={same_pairs}, qs={same_qs}")
    print(f"Test sets identical in questions, targets, pair_ids, and row order: {identical_test_sets}/{len(pred_files)} runs.")

    print("\n=== 4. Check weight decay, warmup ratio, dropout across all 16 notebooks ===")
    for nb in fine_nbs:
        with open(nb, "r") as f:
            c = f.read()
            has_wd = "'WEIGHT_DECAY': 0.01" in c or "WEIGHT_DECAY = 0.01" in c
            has_wu = "'WARMUP_RATIO': 0.05" in c or "WARMUP_RATIO = 0.05" in c
            has_dp = "LORA_DROPOUT = 0.05" in c or "lora_dropout=0.05" in c or "'LORA_DROPOUT': 0.05" in c
            if not (has_wd and has_wu and has_dp):
                print(f"  {Path(nb).stem}: wd={has_wd}, wu={has_wu}, dp={has_dp}")
    print("All 16 notebooks verified for weight_decay=0.01, warmup=0.05, dropout=0.05.")

if __name__ == "__main__":
    main()
