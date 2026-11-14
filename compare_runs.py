"""Corrected paired t-test between two runs of a scoreboard: python compare_runs.py <runs.csv> <run_a> <run_b>"""
import sys
import pandas as pd
from src.evaluate import corrected_paired_test

runs = pd.read_csv(sys.argv[1], dtype={"run": str})
folds = [c for c in runs.columns if c.startswith("fold_")]
a, b = (runs[runs["run"] == r].iloc[0] for r in sys.argv[2:4])
result = corrected_paired_test(a[folds], b[folds], test_train_ratio=1 / (len(folds) - 1))
print(f"{a['model']} ({a['run']}) vs {b['model']} ({b['run']}) on {a['metric']}")
print(f"  mean difference = {result['mean_diff']:+.4f}   wins = {result['wins']}   t = {result['t']:.2f}   p = {result['p_value']:.3f}")