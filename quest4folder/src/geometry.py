from __future__ import annotations

"""Geometric utilities: centroids, front/back flags, spread stats, distances."""

from math import atan2
from typing import Iterable, Tuple, List
import numpy as np

BOARD_CENTER: tuple[float, float] = (10.5, 10.5)


def centroid(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    if xs.size == 0:
        return (0.0, 0.0)
    return float(xs.mean()), float(ys.mean())


def team_centroid(team: list[dict]) -> tuple[float, float]:
    xs = np.array([u["x"] for u in team], dtype=float)
    ys = np.array([u["y"] for u in team], dtype=float)
    return centroid(xs, ys)


def front_flags(team: list[dict], ally_c: tuple[float, float], enemy_c: tuple[float, float]) -> list[bool]:
    ax, ay = ally_c
    ex, ey = enemy_c
    vx, vy = ex - ax, ey - ay
    mx, my = (ax + ex) * 0.5, (ay + ey) * 0.5
    flags: list[bool] = []
    for u in team:
        dx, dy = u["x"] - mx, u["y"] - my
        flags.append((dx * vx + dy * vy) > 0)
    return flags


def team_spread_stats(team: list[dict]) -> dict:
    xs = np.array([u["x"] for u in team], dtype=float)
    ys = np.array([u["y"] for u in team], dtype=float)
    if xs.size == 0:
        return {
            "var_x": 0.0,
            "var_y": 0.0,
            "lambda1": 0.0,
            "lambda2": 0.0,
            "aspect_ratio": 0.0,
            "principal_angle": 0.0,
        }

    if xs.size == 1:
        # 단일 유닛: 분산/공분산 0, 각도 0으로 정의
        return {
            "var_x": 0.0,
            "var_y": 0.0,
            "lambda1": 0.0,
            "lambda2": 0.0,
            "aspect_ratio": 0.0,
            "principal_angle": 0.0,
        }

    cov = np.cov(np.vstack([xs, ys]))
    vals, vecs = np.linalg.eigh(cov)
    vals = np.sort(vals)
    l2, l1 = float(vals[0]), float(vals[1])
    vec = vecs[:, 1]
    angle = atan2(float(vec[1]), float(vec[0]))
    ar = (l1 / l2) if l2 > 1e-12 else 0.0
    return {
        "var_x": float(xs.var(ddof=1)),
        "var_y": float(ys.var(ddof=1)),
        "lambda1": l1,
        "lambda2": l2,
        "aspect_ratio": ar,
        "principal_angle": angle,
    }


def pairwise_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance matrix between points a and b.

    a: (na, 2), b: (nb, 2)
    returns: (na, nb)
    """
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=float)  # type: ignore[index]
    diff_x = a[:, [0]] - b[:, 0]
    diff_y = a[:, [1]] - b[:, 1]
    return np.sqrt(diff_x * diff_x + diff_y * diff_y)


if __name__ == "__main__":
    # quick demo
    team = [{"x": 0.0, "y": 0.0}, {"x": 2.0, "y": 0.0}]
    c = team_centroid(team)
    print("centroid:", c)

