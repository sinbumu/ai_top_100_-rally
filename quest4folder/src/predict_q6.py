from __future__ import annotations

"""Generate predictions for the test set using LightGBM baseline."""

from pathlib import Path
import json
import pandas as pd

from .io_utils import iter_battles
from .features import battle_features
from .modeling import make_dataframe, fit_full, _split_X_y, predict_prob, predict_label


def make_test_df(test_path: str | Path) -> pd.DataFrame:
    rows: list[dict] = []
    for b in iter_battles(test_path):
        rows.append(battle_features(b))
    df = pd.DataFrame(rows)
    # remove unknown columns
    return df


def main(train_path: str, test_path: str, out_path: str) -> None:
    df_train = make_dataframe(train_path)
    X_train, y_train = _split_X_y(df_train)

    model = fit_full(df_train)

    df_test = make_test_df(test_path)
    # align columns
    train_cols = [c for c in df_train.columns if c not in ("id", "winner", "label")]
    X_test = df_test.reindex(columns=train_cols, fill_value=0.0)

    proba = predict_prob(model, X_test)
    labels = predict_label(proba)
    preds = [{"id": rid, "winner": lab} for rid, lab in zip(df_test["id"].tolist(), labels)]

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)
    print(f"Wrote predictions to {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--test", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    main(args.train, args.test, args.out)


