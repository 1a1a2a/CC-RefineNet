#!/usr/bin/env python3
"""Summarize completed experiment outputs into a Markdown comparison table."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate CC-RefineNet result.json files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Root directory containing experiment outputs.",
    )
    parser.add_argument("--category", type=str, default=None, help="Optional category filter.")
    parser.add_argument("--save", type=Path, default=None, help="Optional path to save Markdown summary.")
    return parser.parse_args()


def _fmt_mean_std(values: list[float]) -> str:
    if not values:
        return "-"
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 1:
        return f"{arr[0]:.4f}"
    return f"{arr.mean():.4f} +/- {arr.std(ddof=0):.4f}"


def _format_table(grouped: dict[tuple[str, str], list[dict[str, Any]]]) -> str:
    header = (
        "| Experiment | Mode | Categories | Params | Rec@1%FPR | "
        "CalibRec | CalibFPR | P-AUROC | AUPRO |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]

    for (exp_name, mode) in sorted(grouped):
        rows = grouped[(exp_name, mode)]
        rec = [r["metrics"]["recall_at_1pct_fpr"] for r in rows]
        crec = [r["metrics"]["test_recall_at_calib_tau"] for r in rows if "test_recall_at_calib_tau" in r["metrics"]]
        cfpr = [r["metrics"]["test_fpr_at_calib_tau"] for r in rows if "test_fpr_at_calib_tau" in r["metrics"]]
        auroc = [r["metrics"]["p_auroc"] for r in rows]
        aupro_v = [r["metrics"]["aupro"] for r in rows]
        params = next(
            (r["cc_refinenet"]["parameters"]["trainable"] for r in rows if r.get("cc_refinenet")),
            0,
        )
        lines.append(
            f"| {exp_name} | {mode} | {len(rows)} | {params:,} | "
            f"{_fmt_mean_std(rec)} | {_fmt_mean_std(crec)} | {_fmt_mean_std(cfpr)} | "
            f"{_fmt_mean_std(auroc)} | {_fmt_mean_std(aupro_v)} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    result_files = sorted(args.output_dir.rglob("result.json"))
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for path in result_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if args.category is not None and payload.get("category") != args.category:
            continue
        key = (
            str(payload.get("experiment_name", "unknown")),
            str(payload.get("mode", "unknown")),
        )
        grouped[key].append(payload)

    if not grouped:
        print(f"No result.json files found under {args.output_dir}")
        return 0

    table = _format_table(grouped)
    print(table)
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(table, encoding="utf-8")
        print(f"Saved summary to {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
