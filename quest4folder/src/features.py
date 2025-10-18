from __future__ import annotations

"""Feature engineering for team and battle representations."""

from typing import Dict, List, Tuple
import numpy as np
from scipy.spatial import ConvexHull

from .geometry import team_centroid, front_flags, team_spread_stats, pairwise_dist


TEAM_TYPES: list[str] = ["aleo", "bras", "cbene", "dgreg", "eyanoo"]


def _type_counts(team: list[dict]) -> dict:
    counts = {t: 0 for t in TEAM_TYPES}
    for u in team:
        t = u["type"]
        if t in counts:
            counts[t] += 1
    return counts


def _points(team: list[dict]) -> np.ndarray:
    if len(team) == 0:
        return np.zeros((0, 2), dtype=float)
    return np.array([[u["x"], u["y"]] for u in team], dtype=float)


def _intra_dist_stats(pts: np.ndarray) -> dict:
    if pts.shape[0] < 2:
        return {"intra_mean": 0.0, "intra_min": 0.0, "intra_max": 0.0}
    # pairwise distances within team
    dists: list[float] = []
    for i in range(pts.shape[0]):
        for j in range(i + 1, pts.shape[0]):
            dx = pts[i, 0] - pts[j, 0]
            dy = pts[i, 1] - pts[j, 1]
            dists.append(float(np.hypot(dx, dy)))
    arr = np.array(dists, dtype=float)
    return {
        "intra_mean": float(arr.mean()) if arr.size else 0.0,
        "intra_min": float(arr.min()) if arr.size else 0.0,
        "intra_max": float(arr.max()) if arr.size else 0.0,
    }


def _convex_hull_area(pts: np.ndarray) -> float:
    if pts.shape[0] < 3:
        return 0.0
    try:
        hull = ConvexHull(pts)
        return float(hull.area)  # in 2D, area property returns perimeter; use volume
    except Exception:
        # scipy ConvexHull in 2D: .volume is the polygon area
        try:
            hull = ConvexHull(pts, qhull_options="QJ")
            return float(getattr(hull, "volume", 0.0))
        except Exception:
            return 0.0


def team_features(team: list[dict], enemy: list[dict]) -> dict:
    c_team = _type_counts(team)
    c_enemy = _type_counts(enemy)

    ctx = {}
    for t in TEAM_TYPES:
        ctx[f"count_{t}"] = c_team.get(t, 0)

    tc = team_centroid(team)
    ec = team_centroid(enemy)
    d_centers = float(np.hypot(tc[0] - ec[0], tc[1] - ec[1]))
    ctx["ally_cx"], ctx["ally_cy"] = tc
    ctx["enemy_cx"], ctx["enemy_cy"] = ec
    ctx["d_centers"] = d_centers

    # front/back ratio
    flags = front_flags(team, tc, ec)
    front_ratio = float(sum(flags)) / float(len(flags)) if flags else 0.0
    ctx["front_ratio"] = front_ratio
    # type-specific front counts
    front_counts = {t: 0 for t in TEAM_TYPES}
    for u, f in zip(team, flags):
        if f:
            front_counts[u["type"]] += 1
    for t in TEAM_TYPES:
        ctx[f"front_{t}"] = front_counts[t]

    # intra distances and convex hull
    pts_ally = _points(team)
    intra = _intra_dist_stats(pts_ally)
    ctx.update(intra)
    area = _convex_hull_area(pts_ally)
    ctx["hull_area"] = float(area)

    # spread / PCA-like stats
    spread = team_spread_stats(team)
    ctx.update(spread)

    # distance to enemy center and nearest enemies
    if len(enemy) == 0 or len(team) == 0:
        ctx["mean_dist_to_enemy_center"] = 0.0
        ctx["mean_nearest_enemy"] = 0.0
    else:
        pts_enemy = _points(enemy)
        # distance to enemy center
        d_to_center = np.sqrt((pts_ally[:, 0] - ec[0]) ** 2 + (pts_ally[:, 1] - ec[1]) ** 2)
        ctx["mean_dist_to_enemy_center"] = float(d_to_center.mean())
        # nearest enemy
        D = pairwise_dist(pts_ally, pts_enemy)
        nearest = D.min(axis=1) if D.size else np.zeros((pts_ally.shape[0],), dtype=float)
        ctx["mean_nearest_enemy"] = float(nearest.mean()) if nearest.size else 0.0

    # alignment between engagement axis and team principal axis
    # Use principal_angle from spread and angle to enemy center axis
    vxe, vye = ec[0] - tc[0], ec[1] - tc[1]
    axis_angle = float(np.arctan2(vye, vxe)) if (vxe != 0 or vye != 0) else 0.0
    angle_diff = float(np.abs(((spread.get("principal_angle", 0.0) - axis_angle + np.pi) % (2*np.pi)) - np.pi))
    ctx["axis_align"] = angle_diff

    return ctx


def matchup_features(team: list[dict], enemy: list[dict]) -> dict:
    # 25 pair type counts
    mat = {(a, b): 0 for a in TEAM_TYPES for b in TEAM_TYPES}
    for ua in team:
        for ub in enemy:
            mat[(ua["type"], ub["type"])] += 1
    out: dict = {}
    for a in TEAM_TYPES:
        for b in TEAM_TYPES:
            out[f"pair_{a}_{b}"] = mat[(a, b)]

    # distance summaries
    A = _points(team)
    B = _points(enemy)
    if A.size == 0 or B.size == 0:
        out.update({"match_mean": 0.0, "match_median": 0.0, "match_min": 0.0})
    else:
        D = pairwise_dist(A, B)
        out["match_mean"] = float(D.mean())
        out["match_median"] = float(np.median(D))
        out["match_min"] = float(D.min())
    return out


def _diff_features(blue: dict, red: dict) -> dict:
    keys = sorted(set(blue.keys()) | set(red.keys()))
    diff = {}
    for k in keys:
        if k in ("ally_cx", "ally_cy", "enemy_cx", "enemy_cy"):
            # skip coordinate keys; they are not symmetric across teams
            continue
        bv = blue.get(k, 0.0)
        rv = red.get(k, 0.0)
        if isinstance(bv, (int, float)) and isinstance(rv, (int, float)):
            diff[f"diff_{k}"] = float(bv) - float(rv)
    return diff


def battle_features(battle: dict) -> dict:
    blue: list[dict] = battle["blue"]
    red: list[dict] = battle["red"]

    blue_team = team_features(blue, red)
    red_team = team_features(red, blue)
    blue_match = matchup_features(blue, red)
    red_match = matchup_features(red, blue)

    # merge
    blue_all = {**blue_team, **blue_match}
    red_all = {**red_team, **red_match}
    diff = _diff_features(blue_all, red_all)
    out = {
        "id": battle.get("id", ""),
        **diff,
        "n_blue": len(blue),
        "n_red": len(red),
        "n_total": len(blue) + len(red),
    }
    if "winner" in battle:
        out["winner"] = battle["winner"]
    return out


if __name__ == "__main__":
    # quick smoke test
    b = {
        "id": "demo",
        "blue": [{"type": "aleo", "x": 0, "y": 0}],
        "red": [{"type": "bras", "x": 1, "y": 0}],
    }
    print(battle_features(b))


