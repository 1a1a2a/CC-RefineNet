#!/usr/bin/env python3
"""Run an experiment across all 15 MVTec AD categories in parallel across GPUs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cc_refinenet.config import DEFAULT_CONFIG_PATH, load_config
from cc_refinenet.data import FOLD_DEFECTS

# Ordered roughly descending by dataset size for balanced multi-GPU scheduling.
ALL_15_CATEGORIES: list[str] = [
    "hazelnut",
    "screw",
    "pill",
    "carpet",
    "zipper",
    "grid",
    "leather",
    "capsule",
    "cable",
    "tile",
    "wood",
    "metal_nut",
    "bottle",
    "transistor",
    "toothbrush",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all 15 MVTec categories in parallel across GPUs.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--name", type=str, default=None, help="Override experiment_name.")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0], help="Physical GPU PCI IDs.")
    parser.add_argument("--categories", type=str, nargs="+", default=None, help="Optional category subset.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Dot-path config override passed to run.py.",
    )
    parser.add_argument("--cache-only", action="store_true", help="Only extract and save caches.")
    parser.add_argument("--no-resume", action="store_true", help="Train from scratch without resuming.")
    return parser.parse_args()


def _assign_buckets(categories: list[str], n_gpus: int) -> list[list[str]]:
    buckets: list[list[str]] = [[] for _ in range(n_gpus)]
    for idx, cat in enumerate(categories):
        row = idx // n_gpus
        col = idx % n_gpus
        target = col if (row % 2 == 0) else (n_gpus - 1 - col)
        buckets[target].append(cat)
    return buckets


def _summarize_experiment(output_dir: Path, exp_name: str, categories: list[str]) -> dict[str, Any]:
    exp_dir = output_dir / exp_name
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for cat in categories:
        files = sorted((exp_dir / cat).glob("*/result.json")) if (exp_dir / cat).is_dir() else []
        if not files:
            missing.append(cat)
            continue
        rows.append(json.loads(files[0].read_text(encoding="utf-8")))

    def _avg(vals: list[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    rec = [r["metrics"]["recall_at_1pct_fpr"] for r in rows]
    crec = [r["metrics"]["test_recall_at_calib_tau"] for r in rows if "test_recall_at_calib_tau" in r["metrics"]]
    cfpr = [r["metrics"]["test_fpr_at_calib_tau"] for r in rows if "test_fpr_at_calib_tau" in r["metrics"]]
    auroc = [r["metrics"]["p_auroc"] for r in rows]
    aupro = [r["metrics"]["aupro"] for r in rows]

    trainable_params: int | None = None
    for r in rows:
        if r.get("cc_refinenet") and trainable_params is None:
            trainable_params = int(r["cc_refinenet"]["parameters"]["trainable"])

    summary = {
        "experiment_name": exp_name,
        "completed_categories": len(rows),
        "missing_categories": missing,
        "trainable_params": trainable_params,
        "macro_rec_1pct_fpr": _avg(rec),
        "macro_calib_rec": _avg(crec),
        "macro_calib_fpr": _avg(cfpr),
        "macro_p_auroc": _avg(auroc),
        "macro_aupro": _avg(aupro),
        "per_category": {
            r["category"]: {
                "rec_1pct": r["metrics"]["recall_at_1pct_fpr"],
                "calib_rec": r["metrics"].get("test_recall_at_calib_tau"),
                "calib_fpr": r["metrics"].get("test_fpr_at_calib_tau"),
                "p_auroc": r["metrics"]["p_auroc"],
                "aupro": r["metrics"]["aupro"],
            }
            for r in rows
        },
    }
    if rows:
        (exp_dir / "summary_15class.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return summary


def main() -> int:
    args = parse_args()
    categories = args.categories if args.categories is not None else ALL_15_CATEGORIES
    unknown = [c for c in categories if c not in FOLD_DEFECTS]
    if unknown:
        raise ValueError(f"Unknown categories: {unknown}")

    overrides = list(args.overrides)
    if args.name is not None:
        overrides.append(f"experiment_name={args.name}")
    cfg = load_config(args.config, overrides=overrides)
    exp_name = str(cfg["experiment_name"])
    output_dir = Path(cfg["paths"]["output_dir"])
    log_dir = output_dir / exp_name / "_launcher_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    buckets = _assign_buckets(categories, len(args.gpus))
    started = time.perf_counter()
    print(
        f"[run_all15] exp={exp_name} mode={cfg['mode']} cache_only={args.cache_only} "
        f"gpus={args.gpus} categories={len(categories)}",
        flush=True,
    )

    procs: list[tuple[int, list[str], subprocess.Popen, Path]] = []
    for gpu_id, cats in zip(args.gpus, buckets, strict=True):
        if not cats:
            continue
        worker_log = log_dir / f"gpu{gpu_id}.log"
        parts = []
        for cat in cats:
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run.py"),
                "--config",
                str(args.config),
                "--category",
                cat,
                "--device",
                "cuda:0",
            ]
            if args.name is not None:
                cmd += ["--name", args.name]
            for ov in args.overrides:
                cmd += ["--set", ov]
            if args.cache_only:
                cmd.append("--cache-only")
            if args.no_resume:
                cmd.append("--no-resume")
            parts.append(" ".join(subprocess.list2cmdline([arg]) for arg in cmd))
        shell_cmd = " && ".join(parts)
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["PYTHONUNBUFFERED"] = "1"
        handle = worker_log.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            ["bash", "-lc", shell_cmd],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        procs.append((gpu_id, cats, proc, worker_log))
        print(f"  GPU {gpu_id} -> {cats} (log: {worker_log})", flush=True)

    failed = []
    for gpu_id, cats, proc, worker_log in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((gpu_id, rc, str(worker_log)))
            print(f"[ERROR] GPU {gpu_id} exited with code {rc}; see {worker_log}", flush=True)
        else:
            print(f"[OK] GPU {gpu_id} finished {len(cats)} categories", flush=True)

    elapsed = time.perf_counter() - started
    if failed:
        print(f"[run_all15] FAILED after {elapsed:.1f}s: {failed}", flush=True)
        return 1

    print(f"[run_all15] ALL DONE in {elapsed:.1f}s", flush=True)
    if not args.cache_only:
        summary = _summarize_experiment(output_dir, exp_name, categories)
        print(
            f"[SUMMARY] exp={exp_name} n={summary['completed_categories']} "
            f"params={summary['trainable_params']} "
            f"Rec@1%FPR={summary['macro_rec_1pct_fpr']:.4f} "
            f"CalibRec={summary['macro_calib_rec']:.4f} "
            f"CalibFPR={summary['macro_calib_fpr']:.4f} "
            f"P-AUROC={summary['macro_p_auroc']:.4f} "
            f"AUPRO={summary['macro_aupro']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
