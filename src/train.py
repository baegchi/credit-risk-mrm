"""Train + compare PD models: Logistic Regression, XGBoost, LightGBM.

Class imbalance is handled explicitly (balanced weights / scale_pos_weight).
Artifacts: models/<name>.pkl (sklearn-style predict_proba), models/metrics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.data_pipeline import prepare
from src.utils import discrimination_metrics


def build_models(y_train: np.ndarray) -> dict:
    pos = max(int(y_train.sum()), 1)
    neg = len(y_train) - pos
    spw = neg / pos
    models: dict = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced"),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.05,
            min_child_weight=100, reg_lambda=10.0, reg_alpha=0.5,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=spw, eval_metric="logloss",
            tree_method="hist", n_jobs=-1, random_state=42)
    except ImportError:
        print("[train] xgboost not installed — skipping.")
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = LGBMClassifier(
            n_estimators=500, max_depth=4, num_leaves=15, learning_rate=0.05,
            min_child_samples=300, reg_lambda=10.0,
            subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1)
    except ImportError:
        print("[train] lightgbm not installed — skipping.")
    return models


def main(models_dir: str = "models", data_dir: str = "data") -> dict:
    X_train, X_valid, X_test, y_train, y_valid, y_test, _, feature_names, _ = prepare(data_dir, models_dir)
    print(f"train={X_train.shape} valid={X_valid.shape} test(OOT)={X_test.shape} "
          f"train_default_rate={y_train.mean():.4f}")

    models = build_models(y_train)
    summary: dict = {}
    for name, mdl in models.items():
        if name == "lightgbm":
            try:
                import lightgbm as lgb
                try:
                    mdl.fit(X_train, y_train, eval_X=X_valid, eval_y=y_valid,
                            callbacks=[lgb.early_stopping(50, verbose=False)])
                except TypeError:  # older lightgbm (<4.x) sklearn API
                    mdl.fit(X_train, y_train, eval_set=[(X_valid, y_valid)],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
            except Exception as e:
                print(f"[train] lightgbm early stopping unavailable ({e}) — plain fit.")
                mdl.fit(X_train, y_train)
        else:
            mdl.fit(X_train, y_train)
        out = Path(models_dir) / f"{name}.pkl"
        joblib.dump(mdl, out)
        m = {
            "train": discrimination_metrics(y_train, mdl.predict_proba(X_train)[:, 1]),
            "validation": discrimination_metrics(y_valid, mdl.predict_proba(X_valid)[:, 1]),
            "oot_test": discrimination_metrics(y_test, mdl.predict_proba(X_test)[:, 1]),
        }
        summary[name] = m
        print(f"[{name}] AUC train={m['train']['roc_auc']:.4f} "
              f"valid={m['validation']['roc_auc']:.4f} oot={m['oot_test']['roc_auc']:.4f}")

    # Champion = best validation AUC.
    champion = max(summary, key=lambda k: summary[k]["validation"]["roc_auc"])
    summary["_champion"] = champion
    with open(Path(models_dir) / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"champion: {champion}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--data-dir", default="data")
    a = ap.parse_args()
    main(a.models_dir, a.data_dir)
