"""How often do the most unusual people reoffend, compared with everyone else? python anomaly_check.py"""
import numpy as np
import yaml

from src.data import load_data
from src.preprocessing import (AnomalyScore, build_preprocessor, clean_dataset, drop_duplicate_rows,
                               split_dev_test, split_features_target)

with open("config.yaml") as f:
    config = yaml.safe_load(f)

# the same development rows as main.py
df = clean_dataset(load_data(config["data"]["path"]), config["diagnostics"])
df = drop_duplicate_rows(df, config["diagnostics"].get("id_column"))
X, y, extras = split_features_target(df, config["data"], config["preprocessing"].get("mnar_indicator_sources", []))
X_dev, _, y_dev, _, _, _ = split_dev_test(X, y, extras, config["test_set"]["size"], config["test_set"]["random_state"])

# the detectors see what they see in the pipeline: the preprocessed features
Z = build_preprocessor(config["preprocessing"]).fit_transform(X_dev, y_dev)
y_dev = np.asarray(y_dev)
anomaly = config.get("anomaly") or {}

for method in ["isolation_forest", "lof"]:
    step = AnomalyScore(method=method, n_neighbors=anomaly.get("n_neighbors", 20),
                        random_state=anomaly.get("random_state", 42))
    score = step.fit_transform(Z)[:, -1]                 # the anomaly_score column
    top = score >= np.quantile(score, 0.95)              # the 5% most unusual
    print(f"{method:<17s} top 5% (n = {top.sum()}): {y_dev[top].mean():.2f}   "
          f"everyone else (n = {(~top).sum()}): {y_dev[~top].mean():.2f}")