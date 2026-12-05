"""Image-level (cluster) paired bootstrap for exact-match differences between two runs.
Resamples whole test images (all 34 questions of an image move together), so it respects
the dependence between rows of one image. Exploratory: it only captures test-set sampling,
not seed-to-seed or training variance (every run here has a single seed).

Usage example (adjust paths and, if needed, column names):
  python cluster_bootstrap.py --cluster-col pair_id --target-col target --pred-col prediction \
     --run Q_qkvo4=path/to/qwen_qkvo_r4/test_predictions.csv --run Q_qkvo8=... \
     --compare Q_qkvo4:Q_qkvo8 --compare Q_qkvo4:Q_qv8
  python cluster_bootstrap.py --show-columns --run X=path/to/test_predictions.csv

The script ASSERTS 73 clusters of 34 rows (592/73/73 split); the earlier run used 72, which
means the cluster key it used merged two images or dropped one. Fix the key, do not edit the assert.
"""
import argparse, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="append", default=[], help="KEY=path to test_predictions.csv")
ap.add_argument("--compare", action="append", default=[], help="A:B  -> reports EM(A)-EM(B) in points")
ap.add_argument("--cluster-col", default="pair_id")
ap.add_argument("--target-col", default="target")
ap.add_argument("--pred-col", default="prediction")
ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--show-columns", action="store_true")
a = ap.parse_args()

runs = {}
for s in a.run:
    k, p = s.split("=", 1)
    runs[k] = pd.read_csv(p)
if a.show_columns:
    for k, d in runs.items():
        print(k, d.shape, list(d.columns))
    sys.exit(0)

def em(d):  # same rule as Section 5.4: lower-case, strip leading/trailing whitespace
    return (d[a.pred_col].astype(str).str.strip().str.lower() == d[a.target_col].astype(str).str.strip().str.lower()).to_numpy()

ref = None
for k, d in runs.items():
    for c in (a.cluster_col, a.target_col, a.pred_col):
        if c not in d.columns:
            sys.exit(f"{k}: column '{c}' missing; columns are {list(d.columns)}")
    assert len(d) == 2482, f"{k}: {len(d)} rows, expected 2482"
    key = (d[a.cluster_col].astype(str) + "||" + d[a.target_col].astype(str)).tolist()
    if ref is None: ref = key
    assert key == ref, f"{k}: row order / clusters / targets differ from the first run"
    print(f"{k}: EM = {em(d).mean()*100:.4f}% ({em(d).sum()} of {len(d)})  -> compare with metrics_table.csv")

first = next(iter(runs.values()))
codes, uniq = pd.factorize(first[a.cluster_col])
C = len(uniq)
assert C == 73, f"{C} clusters found, expected 73 (592/73/73 split)"
n_c = np.bincount(codes)
assert set(n_c) == {34}, f"cluster sizes {sorted(set(n_c))}, expected all 34"
rng = np.random.default_rng(a.seed)
idx = rng.integers(0, C, size=(a.B, C))  # same resamples for every comparison (paired)
for cmp_ in a.compare:
    A, Bk = cmp_.split(":")
    diff = em(runs[A]).astype(int) - em(runs[Bk]).astype(int)
    d_c = np.bincount(codes, weights=diff, minlength=C)
    obs = d_c.sum() / n_c.sum() * 100
    boot = d_c[idx].sum(1) / n_c[idx].sum(1) * 100
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{A} - {Bk}: {obs:+.2f} points, 95% cluster-bootstrap interval [{lo:+.2f}, {hi:+.2f}] "
          f"({a.B} resamples of {C} images; rows discordant: {int((diff!=0).sum())})")
