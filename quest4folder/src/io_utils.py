from __future__ import annotations

"""Data I/O utilities for battles JSON.

This module loads raw battles, validates types, and normalizes team/unit
structures into a consistent schema for downstream feature engineering.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Iterable, Literal, TypedDict, Any
import json

UnitType = Literal["aleo", "bras", "cbene", "dgreg", "eyanoo"]


class RawUnit(TypedDict, total=False):
    unit_id: str | int
    type: UnitType
    x: float | int | str
    y: float | int | str


class RawTeam(TypedDict):
    units: list[RawUnit] | list[dict]


class RawBattle(TypedDict, total=False):
    id: str
    blue: Iterable[dict] | RawTeam
    red: Iterable[dict] | RawTeam
    winner: Literal["blue", "red"]


class Unit(TypedDict):
    unit_id: str
    type: UnitType
    x: float
    y: float


class Battle(TypedDict, total=False):
    id: str
    blue: list[Unit]
    red: list[Unit]
    winner: Literal["blue", "red"]


VALID_TYPES: set[str] = {"aleo", "bras", "cbene", "dgreg", "eyanoo"}


def load_battles(path: str | Path) -> list[dict]:
    """Load battles list from a JSON file.

    The JSON is expected to be a list[dict]. Each dict contains keys
    for `id`, `blue`, `red`, and optionally `winner`.
    """
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Battles JSON must be a list of battles")
    return data


def parse_xy(s: str) -> tuple[float, float]:
    """Parse a coordinate string formatted as "x,y" into floats.
    """
    parts = s.split(",")
    if len(parts) != 2:
        raise ValueError(f"Invalid xy format: {s}")
    x_str, y_str = parts
    return float(x_str), float(y_str)


def _ensure_unit_id(u: dict, idx: int) -> str:
    uid = u.get("unit_id")
    if uid is None:
        return f"u{idx:03d}"
    return str(uid)


def _coerce_xy(u: dict) -> tuple[float, float]:
    # 1) support 'at': "x,y"
    at = u.get("at")
    if isinstance(at, str):
        x, y = parse_xy(at)
        return float(x), float(y)

    # 2) support separate x, y (numbers) or x as "x,y"
    x = u.get("x")
    y = u.get("y")
    if isinstance(x, str) and "," in x and y is None:
        return parse_xy(x)
    if x is None or y is None:
        raise ValueError("Unit must have x and y")
    return float(x), float(y)


def _normalize_team_array(raw: Iterable[dict]) -> list[Unit]:
    norm: list[Unit] = []
    for idx, u in enumerate(raw):
        utype = u.get("type")
        if utype not in VALID_TYPES:
            raise ValueError(f"Invalid unit type: {utype}")
        x, y = _coerce_xy(u)
        unit: Unit = {
            "unit_id": _ensure_unit_id(u, idx),
            "type": utype,  # type: ignore[assignment]
            "x": float(x),
            "y": float(y),
        }
        norm.append(unit)
    return norm


def normalize_teams(battle: RawBattle) -> Battle:
    """Normalize a raw battle into canonical structure.

    Supports both list-of-units and {"units": [...]} team formats.
    Ensures unit types are valid and coordinates are numeric.
    """
    bid = str(battle.get("id", ""))

    def resolve_team(t: Any) -> list[Unit]:
        if isinstance(t, dict) and "units" in t:
            return _normalize_team_array(t["units"])  # type: ignore[index]
        if isinstance(t, list):
            return _normalize_team_array(t)
        raise ValueError("Team must be list or {units: [...]} object")

    blue = resolve_team(battle.get("blue", []))
    red = resolve_team(battle.get("red", []))
    out: Battle = {"id": bid, "blue": blue, "red": red}
    w = battle.get("winner")
    if w in ("blue", "red"):
        out["winner"] = w
    return out


def iter_battles(path: str | Path) -> Iterator[Battle]:
    """Yield normalized battles one by one."""
    for b in load_battles(path):
        yield normalize_teams(b)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True)
    args = parser.parse_args()
    cnt = 0
    for _ in iter_battles(args.path):
        cnt += 1
    print(f"Loaded {cnt} battles from {args.path}")


