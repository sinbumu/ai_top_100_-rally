from __future__ import annotations

"""One-to-one matching strategies between two point sets."""

from typing import List, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


def _dist_matrix(ptsA: np.ndarray, ptsB: np.ndarray) -> np.ndarray:
    if ptsA.size == 0 or ptsB.size == 0:
        return np.zeros((ptsA.shape[0], ptsB.shape[0]), dtype=float)
    dx = ptsA[:, [0]] - ptsB[:, 0]
    dy = ptsA[:, [1]] - ptsB[:, 1]
    return np.sqrt(dx * dx + dy * dy)


def hungarian_pairs(ptsA: np.ndarray, ptsB: np.ndarray) -> list[tuple[int, int, float]]:
    """Return optimal pairs (i, j, distance) using Hungarian algorithm.

    Works best when sizes are equal. For unequal sizes, the assignment will
    match up to min(len(A), len(B)) pairs.
    """
    D = _dist_matrix(ptsA, ptsB)
    if D.size == 0:
        return []
    ri, cj = linear_sum_assignment(D)
    out: list[tuple[int, int, float]] = []
    for i, j in zip(ri.tolist(), cj.tolist()):
        out.append((i, j, float(D[i, j])))
    return out


def greedy_pairs(ptsA: np.ndarray, ptsB: np.ndarray) -> list[tuple[int, int, float]]:
    """Greedy O(n^2) nearest-neighbor matching.

    Useful as a fallback when Hungarian is not ideal or sizes differ a lot.
    """
    D = _dist_matrix(ptsA, ptsB)
    if D.size == 0:
        return []
    na, nb = D.shape
    usedA = np.zeros(na, dtype=bool)
    usedB = np.zeros(nb, dtype=bool)
    out: list[tuple[int, int, float]] = []
    # iteratively pick the smallest available distance
    while True:
        masked = D.copy()
        masked[usedA, :] = np.inf
        masked[:, usedB] = np.inf
        i, j = np.unravel_index(np.argmin(masked), masked.shape)
        if not np.isfinite(masked[i, j]):
            break
        usedA[i] = True
        usedB[j] = True
        out.append((int(i), int(j), float(D[i, j])))
    return out


def best_pairs(ptsA: np.ndarray, ptsB: np.ndarray) -> list[tuple[int, int, float]]:
    """Choose Hungarian when sizes are equal; otherwise use greedy."""
    if ptsA.shape[0] == ptsB.shape[0]:
        return hungarian_pairs(ptsA, ptsB)
    return greedy_pairs(ptsA, ptsB)


if __name__ == "__main__":
    import numpy as np
    A = np.array([[0.0, 0.0], [1.0, 0.0]])
    B = np.array([[0.1, 0.0], [2.0, 0.0]])
    print("hungarian:", hungarian_pairs(A, B))
    print("greedy:", greedy_pairs(A, B))

