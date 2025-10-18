#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
OUT = ROOT / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, default=str(ROOT / "train_battles.json"))
    parser.add_argument("--test", type=str, default=str(ROOT / "test_battles.json"))
    parser.add_argument("--outdir", type=str, default=str(OUT))
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    # 1) Q1~Q5 분석 실행
    cmd_analysis = [
        sys.executable,
        "-m",
        "src.analysis_q1toq5",
        "--train",
        args.train,
        "--out",
        args.outdir,
    ]
    print("[run_all] Running:", " ".join(cmd_analysis))
    subprocess.check_call(cmd_analysis, cwd=str(ROOT))

    # 2) 테스트 예측 실행
    pred_path = str(OUT / "predictions.json")
    cmd_predict = [
        sys.executable,
        "-m",
        "src.predict_q6",
        "--train",
        args.train,
        "--test",
        args.test,
        "--out",
        pred_path,
    ]
    print("[run_all] Running:", " ".join(cmd_predict))
    subprocess.check_call(cmd_predict, cwd=str(ROOT))

    print("[run_all] Outputs written:")
    print(" -", pred_path)


if __name__ == "__main__":
    main()
PY
