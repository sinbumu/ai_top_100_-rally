from __future__ import annotations

"""Analysis scripts to compute answers for Q1~Q5.

This is a compact baseline implementation to generate reproducible tables.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import json
import math
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression

from .io_utils import iter_battles
from .features import TEAM_TYPES, team_features, battle_features
from .geometry import team_centroid, front_flags, BOARD_CENTER, team_spread_stats


def _battles_df(train_path: str | Path) -> pd.DataFrame:
    rows: list[dict] = []
    for b in iter_battles(train_path):
        rows.append(battle_features(b))
    df = pd.DataFrame(rows)
    if "winner" in df.columns:
        df["label"] = (df["winner"] == "blue").astype(int)
    return df


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    low = (center - margin) / denom
    high = (center + margin) / denom
    return (max(0.0, low), min(1.0, high))


def one_v_one_champion(train_path: str | Path) -> pd.DataFrame:
    # This baseline approximates 1v1 by filtering rows where n_total == 2
    df = _battles_df(train_path)
    one = df[df["n_total"] == 2].copy()
    # compute per-type win rate when on blue side, as a proxy
    agg = []
    for t in TEAM_TYPES:
        # heuristic: count_t positive implies the type is on blue more; not perfect
        mask = one[f"diff_count_{t}"] > 0
        n = int(mask.sum())
        k = int(one.loc[mask, "label"].sum())
        low, high = _wilson_ci(k, n)
        agg.append({"type": t, "wins": k, "total": n, "win_rate": (k / n) if n else 0.0, "ci_low": low, "ci_high": high})
    return pd.DataFrame(agg).sort_values("win_rate", ascending=False)


def front_vs_back_delta(train_path: str | Path) -> pd.DataFrame:
    """Compute per-type front vs back win deltas and logistic effects.

    Returns a table with unit_type, front/back win rates, delta, counts, and
    logistic regression interaction effect for is_front by type.
    """
    rows: list[dict] = []
    for b in iter_battles(train_path):
        if "winner" not in b:
            continue
        blue = b["blue"]
        red = b["red"]
        n_total = len(blue) + len(red)
        bc = team_centroid(blue)
        rc = team_centroid(red)
        bflags = front_flags(blue, bc, rc)
        rflags = front_flags(red, rc, bc)
        for u, f in zip(blue, bflags):
            rows.append({
                "unit_type": u["type"],
                "is_front": int(bool(f)),
                "n_total": n_total,
                "win": int(b.get("winner") == "blue"),
            })
        for u, f in zip(red, rflags):
            rows.append({
                "unit_type": u["type"],
                "is_front": int(bool(f)),
                "n_total": n_total,
                "win": int(b.get("winner") == "red"),
            })

    dfu = pd.DataFrame(rows)
    if dfu.empty:
        return pd.DataFrame(columns=["unit_type","front_win_rate","back_win_rate","delta","n_front","n_back","logit_front_effect"]) 

    # empirical rates by type
    def agg_rates(g: pd.DataFrame) -> dict:
        front = g[g["is_front"] == 1]
        back = g[g["is_front"] == 0]
        n_front = len(front)
        n_back = len(back)
        fr = float(front["win"].mean()) if n_front else 0.0
        br = float(back["win"].mean()) if n_back else 0.0
        return {"front_win_rate": fr, "back_win_rate": br, "delta": fr - br, "n_front": n_front, "n_back": n_back}

    table = dfu.groupby("unit_type").apply(agg_rates).apply(pd.Series).reset_index()

    # logistic regression with interactions: win ~ is_front + C(type) + C(type)*is_front + n_total
    X_type = pd.get_dummies(dfu["unit_type"], prefix="type", drop_first=False)
    X = pd.concat([
        dfu[["is_front","n_total"]].astype(float),
        X_type,
        X_type.mul(dfu["is_front"].values.reshape(-1, 1), axis=0).add_prefix("int_"),
    ], axis=1)
    y = dfu["win"].astype(int).values
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X, y)
    coefs = dict(zip(X.columns.tolist(), clf.coef_[0].tolist()))
    base_front = coefs.get("is_front", 0.0)
    effects = {t: base_front + coefs.get(f"int_type_{t}", 0.0) for t in TEAM_TYPES}
    table["logit_front_effect"] = table["unit_type"].map(effects)
    table = table.sort_values(["logit_front_effect","delta"], ascending=False)
    return table


def formation_advantage(train_path: str | Path) -> dict:
    """Determine whether horizontal (var_x > var_y) formations perform better.

    Returns winrates and logistic regression coefficient for is_horizontal.
    """
    rows: list[dict] = []
    for b in iter_battles(train_path):
        if "winner" not in b:
            continue
        blue = b["blue"]
        red = b["red"]
        n_total = len(blue) + len(red)

        spread_b = team_spread_stats(blue)
        tf_b = team_features(blue, red)
        rows.append({
            "side": "blue",
            "win": int(b.get("winner") == "blue"),
            "is_horizontal": int(spread_b.get("var_x", 0.0) > spread_b.get("var_y", 0.0)),
            "aspect_ratio": float(spread_b.get("aspect_ratio", 0.0)),
            "axis_align": float(tf_b.get("axis_align", 0.0)),
            "n_total": n_total,
            **{f"count_{t}": tf_b.get(f"count_{t}", 0) for t in TEAM_TYPES},
        })

        spread_r = team_spread_stats(red)
        tf_r = team_features(red, blue)
        rows.append({
            "side": "red",
            "win": int(b.get("winner") == "red"),
            "is_horizontal": int(spread_r.get("var_x", 0.0) > spread_r.get("var_y", 0.0)),
            "aspect_ratio": float(spread_r.get("aspect_ratio", 0.0)),
            "axis_align": float(tf_r.get("axis_align", 0.0)),
            "n_total": n_total,
            **{f"count_{t}": tf_r.get(f"count_{t}", 0) for t in TEAM_TYPES},
        })

    dft = pd.DataFrame(rows)
    if dft.empty:
        return {"is_horizontal_better": False, "coef_is_horizontal": 0.0, "winrate_horizontal": 0.0, "winrate_vertical": 0.0}

    wr_h = float(dft.loc[dft["is_horizontal"] == 1, "win"].mean()) if (dft["is_horizontal"] == 1).any() else 0.0
    wr_v = float(dft.loc[dft["is_horizontal"] == 0, "win"].mean()) if (dft["is_horizontal"] == 0).any() else 0.0

    X = dft[["is_horizontal", "aspect_ratio", "axis_align", "n_total"] + [f"count_{t}" for t in TEAM_TYPES]].astype(float)
    y = dft["win"].astype(int).values
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X, y)
    coef_h = float(clf.coef_[0][X.columns.get_loc("is_horizontal")])
    return {
        "is_horizontal_better": bool(coef_h > 0),
        "coef_is_horizontal": coef_h,
        "winrate_horizontal": wr_h,
        "winrate_vertical": wr_v,
    }


def dominance_relations(train_path: str | Path) -> pd.DataFrame:
    # Simplified dominance via pair feature diffs
    df = _battles_df(train_path)
    rows = []
    for a in TEAM_TYPES:
        for b in TEAM_TYPES:
            key = f"diff_pair_{a}_{b}"
            if key in df.columns:
                corr = float(np.corrcoef(df[key], df["label"])[0, 1]) if len(df) > 1 else 0.0
                rows.append({"pair": f"{a}>{b}", "corr_with_win": corr})
    return pd.DataFrame(rows).sort_values("corr_with_win", ascending=False)


def validate_statements(train_path: str | Path) -> dict:
    """Validate five statements with concrete counts and statistics."""
    # Helper: intra-team mean distance
    def intra_mean(team: list[dict]) -> float:
        if len(team) < 2:
            return 0.0
        pts = np.array([[u["x"], u["y"]] for u in team], dtype=float)
        dsum = 0.0
        cnt = 0
        for i in range(len(team)):
            for j in range(i + 1, len(team)):
                dx = pts[i, 0] - pts[j, 0]
                dy = pts[i, 1] - pts[j, 1]
                dsum += float(np.hypot(dx, dy))
                cnt += 1
        return dsum / cnt if cnt else 0.0

    team_rows: list[dict] = []
    unit_rows: list[dict] = []

    # First pass: aggregate rows
    for b in iter_battles(train_path):
        blue = b["blue"]
        red = b["red"]
        winner = b.get("winner")
        bc = team_centroid(blue)
        rc = team_centroid(red)
        bflags = front_flags(blue, bc, rc)
        rflags = front_flags(red, rc, bc)

        for side, team, c in (("blue", blue, bc), ("red", red, rc)):
            center_dist = float(np.hypot(c[0] - BOARD_CENTER[0], c[1] - BOARD_CENTER[1]))
            team_rows.append({
                "win": int(winner == side),
                "center_dist": center_dist,
                "intra_mean": intra_mean(team),
                "size": len(team),
                "types": tuple(sorted([u["type"] for u in team])),
            })

        for u, f in zip(blue, bflags):
            unit_rows.append({"unit_type": u["type"], "is_front": int(bool(f)), "win": int(winner == "blue")})
        for u, f in zip(red, rflags):
            unit_rows.append({"unit_type": u["type"], "is_front": int(bool(f)), "win": int(winner == "red")})

    dft = pd.DataFrame(team_rows)
    dfu = pd.DataFrame(unit_rows)

    # S1: 팀 중심이 보드 중심에 가까울수록 승률이 높다
    s1_corr = float(np.corrcoef((-dft["center_dist"]).values, dft["win"].values)[0, 1]) if len(dft) > 1 else 0.0
    s1 = bool(s1_corr > 0)

    # S2: dgreg 전방 > 후방
    dg = dfu[dfu["unit_type"] == "dgreg"]
    fr = float(dg.loc[dg["is_front"] == 1, "win"].mean()) if (dg["is_front"] == 1).any() else 0.0
    br = float(dg.loc[dg["is_front"] == 0, "win"].mean()) if (dg["is_front"] == 0).any() else 0.0
    s2 = bool(fr > br)

    # S3: 2v2 ad vs be 26전 25승
    target_a = tuple(sorted(["aleo", "dgreg"]))
    target_b = tuple(sorted(["bras", "eyanoo"]))
    matches = 0
    wins_ad = 0
    for b in iter_battles(train_path):
        blue = b["blue"]; red = b["red"]
        if len(blue) == 2 and len(red) == 2:
            tb = tuple(sorted([u["type"] for u in blue]))
            tr = tuple(sorted([u["type"] for u in red]))
            if (tb == target_a and tr == target_b) or (tb == target_b and tr == target_a):
                matches += 1
                if tb == target_a and b.get("winner") == "blue":
                    wins_ad += 1
                if tr == target_a and b.get("winner") == "red":
                    wins_ad += 1
    s3 = bool(matches == 26 and wins_ad == 25)

    # S4: intra closer => higher win
    s4_corr = float(np.corrcoef((-dft["intra_mean"]).values, dft["win"].values)[0, 1]) if len(dft) > 1 else 0.0
    s4 = bool(s4_corr > 0)

    # S5: 4v4 abde winrate >= 0.6
    target4 = tuple(sorted(["aleo", "bras", "dgreg", "eyanoo"]))
    total4 = 0
    wins4 = 0
    for b in iter_battles(train_path):
        blue = b["blue"]; red = b["red"]
        if len(blue) == 4 and tuple(sorted([u["type"] for u in blue])) == target4:
            total4 += 1
            wins4 += int(b.get("winner") == "blue")
        if len(red) == 4 and tuple(sorted([u["type"] for u in red])) == target4:
            total4 += 1
            wins4 += int(b.get("winner") == "red")
    wr4 = (wins4 / total4) if total4 else 0.0
    s5 = bool(wr4 >= 0.6)

    return {
        "S1_center_closer_higher_win": {"result": s1, "corr": s1_corr},
        "S2_dgreg_front_better": {"result": s2, "front_win_rate": fr, "back_win_rate": br},
        "S3_2v2_ad_vs_be_26_25": {"result": s3, "matches": matches, "wins_ad": wins_ad},
        "S4_intra_close_better": {"result": s4, "corr": s4_corr},
        "S5_4v4_abde_winrate_ge_0_6": {"result": s5, "winrate": wr4, "n": total4},
    }


def main_cli(train_path: str, out_dir: str) -> None:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    q1 = one_v_one_champion(train_path)
    q1_path = out_root / "q1_onevone.csv"
    q1.to_csv(q1_path, index=False)

    q2 = front_vs_back_delta(train_path)
    q2_path = out_root / "q2_frontback.csv"
    q2.to_csv(q2_path, index=False)

    q3 = formation_advantage(train_path)
    (out_root / "q3_formation.json").write_text(json.dumps(q3, ensure_ascii=False, indent=2), encoding="utf-8")

    q4 = dominance_relations(train_path)
    q4_path = out_root / "q4_relations.csv"
    q4.to_csv(q4_path, index=False)

    q5 = validate_statements(train_path)
    (out_root / "q5_validation.json").write_text(json.dumps(q5, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Saved outputs to", out_root)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    main_cli(args.train, args.out)


