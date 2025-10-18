from __future__ import annotations

"""Modeling utilities: dataframe creation, CV training, fit, predict."""

from typing import Tuple, Dict, Any
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
import lightgbm as lgb

from .io_utils import iter_battles
from .features import battle_features


RANDOM_STATE = 42


def make_dataframe(train_path: str | Path) -> pd.DataFrame:
    rows: list[dict] = []
    for b in iter_battles(train_path):
        rows.append(battle_features(b))
    df = pd.DataFrame(rows)
    # label encode winner: blue=1, red=0
    if "winner" in df.columns:
        df["label"] = (df["winner"] == "blue").astype(int)
    return df


def _split_X_y(df: pd.DataFrame, label_col: str = "label") -> tuple[pd.DataFrame, np.ndarray]:
    ignore = {"id", "winner", label_col}
    feature_cols = [c for c in df.columns if c not in ignore]
    X = df[feature_cols].fillna(0.0)
    y = df[label_col].values.astype(int)
    return X, y


def cv_train(df: pd.DataFrame, label_col: str = "label") -> tuple[lgb.LGBMClassifier, dict]:
    X, y = _split_X_y(df, label_col)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(X.shape[0], dtype=float)
    importances = np.zeros(X.shape[1], dtype=float)

    params = dict(
        num_leaves=63,
        learning_rate=0.05,
        n_estimators=1000,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
    )

    for train_idx, valid_idx in skf.split(X, y):
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X.iloc[train_idx], y[train_idx],
            eval_set=[(X.iloc[valid_idx], y[valid_idx])],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(100)],
        )
        proba = model.predict_proba(X.iloc[valid_idx])[:, 1]
        oof[valid_idx] = proba
        importances += model.booster_.feature_importance(importance_type="gain")

    auc = roc_auc_score(y, oof)
    acc = accuracy_score(y, (oof >= 0.5).astype(int))
    feat_importances = dict(zip(X.columns.tolist(), (importances / 5.0).tolist()))

    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X, y)
    return final_model, {"auc": float(auc), "acc": float(acc), "feature_importances": feat_importances}


def fit_full(df: pd.DataFrame) -> lgb.LGBMClassifier:
    X, y = _split_X_y(df)
    model = lgb.LGBMClassifier(
        num_leaves=63,
        learning_rate=0.05,
        n_estimators=1000,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
    )
    model.fit(X, y)
    return model


def predict_prob(model: lgb.LGBMClassifier, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def predict_label(proba: np.ndarray) -> list[str]:
    return ["blue" if p >= 0.5 else "red" for p in proba.tolist()]


def top_importances(imp: dict, k: int = 20) -> list[tuple[str, float]]:
    items = sorted(imp.items(), key=lambda x: x[1], reverse=True)
    return items[:k]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    args = parser.parse_args()
    df = make_dataframe(args.train)
    if "label" in df.columns:
        model, metrics = cv_train(df)
        print("metrics:", metrics)
    else:
        print("No labels found in the dataset.")


