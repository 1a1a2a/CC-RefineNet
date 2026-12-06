#!/usr/bin/env python3
"""Run and verify one explicitly selected supervised baseline across all 15 categories."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from run_all15 import ALL_15_CATEGORIES, PROJECT_ROOT, _assign_buckets
from verify_ablations import BGAD_SCORE_FORMULA, METRICS, mask_hashes
from cc_refinenet.config import DEFAULT_CONFIG_PATH, load_config
from cc_refinenet.utils import atomic_json, canonical_sha256


def _verified_result(output: Path, experiment_name: str, category: str, mask_hash: str) -> tuple[dict, dict]:
    row = json.loads((output / "result.json").read_text())
    if experiment_name == "baseline_bgad" and row.get("score_formula") != BGAD_SCORE_FORMULA:
        raise ValueError(f"BGAD scoring formula not verified for {category}")
    locked = yaml.safe_load((output / "config_resolved.yaml").read_text())
    expected_sha = canonical_sha256({key: value for key, value in locked.items() if key != "config_sha256"})
    if (
        row["experiment_name"] != experiment_name
        or (row["category"], row["fold_id"], row["seed"]) != (category, 0, 42)
        or row["noisy_mask_sha256"] != mask_hash
        or row["config_sha256"] != locked["config_sha256"]
        or row["config_sha256"] != expected_sha
        or row["epochs_completed"] != locked["baseline"]["epochs"]
    ):
        raise ValueError(f"Result does not match the experiment protocol for {category}")
    for weight in ("last.pt", "best_train_loss.pt", "checkpoint.pt"):
        if not (output / "weights" / weight).is_file():
            raise FileNotFoundError(output / "weights" / weight)
    if any(not math.isfinite(row["metrics"][key]) for key in METRICS.values()):
        raise ValueError(f"Non-finite metrics for {category}")
    return row, locked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["supersimplenet", "bgad", "prnet", "segdecnet"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--gpus", type=int, nargs="+", default=[1, 3, 4])
    parser.add_argument("--verify-only", action="store_true", help="Verify and summarize results already saved to disk")
    command = sys.argv[1:]
    if "--" not in command:
        args = parser.parse_args(command)
        entry_options = []
    else:
        separator = command.index("--")
        args = parser.parse_args(command[:separator])
        entry_options = command[separator + 1:]
    if not entry_options and not args.verify_only:
        parser.error("Specify the baseline protocol options after --")
    if args.verify_only and "--no-resume" in entry_options:
        parser.error("--verify-only cannot rerun categories")

    cfg = load_config(args.config)
    experiment_name = f"baseline_{args.method}"
    directory = Path(cfg["paths"]["output_dir"]) / experiment_name
    launcher_logs = directory / "_launcher_logs"
    launcher_logs.mkdir(parents=True, exist_ok=True)
    masks = mask_hashes(cfg)
    pending = pending_categories(cfg, directory, experiment_name, masks, entry_options)
    if args.verify_only:
        if pending:
            raise ValueError(f"Missing verified category results for {experiment_name}: {', '.join(pending)}")
        summarize(directory, experiment_name, masks)
        return
    categories = _assign_buckets(pending, len(args.gpus))
    entry = PROJECT_ROOT / "scripts" / f"run_baseline_{args.method}.py"

    def run_gpu(gpu: int, bucket: list[str]) -> None:
        environment = {
            **os.environ,
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "PYTHONUNBUFFERED": "1",
        }
        path = launcher_logs / f"gpu{gpu}.log"
        with path.open("a", encoding="utf-8") as handle:
            for category in bucket:
                print(f"{experiment_name} GPU {gpu} {category} {path}", flush=True)
                subprocess.run(
                    [sys.executable, str(entry), "--config", str(args.config.resolve()),
                     "--category", category, "--device", "cuda:0", *entry_options],
                    cwd=PROJECT_ROOT,
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

    if pending:
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as executor:
            running = [executor.submit(run_gpu, gpu, bucket) for gpu, bucket in zip(args.gpus, categories, strict=True)]
            for job in running:
                job.result()

    summarize(directory, experiment_name, masks)


def pending_categories(cfg: dict, directory: Path, experiment_name: str, masks: dict, entry_options: list[str]) -> list[str]:
    pending = list(ALL_15_CATEGORIES)
    if "--no-resume" not in entry_options:
        protocol = argparse.ArgumentParser(add_help=False)
        protocol.add_argument("--preset")
        protocol.add_argument("--augmentation")
        protocol.add_argument("--dtd-images", type=Path)
        protocol.add_argument("--score-reference")
        requested = vars(protocol.parse_args(entry_options))
        if requested["dtd_images"] is not None:
            requested["dtd_images"] = str(requested["dtd_images"].resolve())
        pending = []
        for category in ALL_15_CATEGORIES:
            output = directory / category / "fold0_seed42"
            result_path = output / "result.json"
            if not result_path.is_file() or (
                experiment_name == "baseline_bgad"
                and json.loads(result_path.read_text()).get("score_formula") != BGAD_SCORE_FORMULA
            ):
                pending.append(category)
                continue
            _, locked = _verified_result(output, experiment_name, category, masks[category])
            if (
                locked["data"] != {**cfg["data"], "category": category}
                or locked["data_root"] != cfg["paths"]["data_root"]
                or locked["noise"] != cfg["noise"]
                or locked["metrics"] != cfg["metrics"]
                or any(value is not None and locked["baseline"].get(key) != value for key, value in requested.items())
            ):
                raise ValueError(f"Completed run for {category} uses a different configuration")
            print(f"{experiment_name} {category} already complete and verified", flush=True)
        pending.sort(key=lambda category: not (directory / category / "fold0_seed42" / "weights" / "checkpoint.pt").is_file())
    return pending


def summarize(directory: Path, experiment_name: str, masks: dict) -> None:
    results = {}
    for category in ALL_15_CATEGORIES:
        output = directory / category / "fold0_seed42"
        row, _ = _verified_result(output, experiment_name, category, masks[category])
        results[category] = row

    identities = {(row["backbone"], tuple(row["input_size"]), row["trainable_params"]) for row in results.values()}
    if len(identities) != 1:
        raise ValueError("Backbone, input size or parameter count differs across categories")
    backbone, size, params = identities.pop()
    macro_metrics = {name: statistics.fmean(row["metrics"][key] for row in results.values()) for name, key in METRICS.items()}
    atomic_json(directory / "summary_15class.json", {
        "experiment_name": experiment_name,
        "completed_categories": len(results),
        "backbone": backbone,
        "input_size": list(size),
        "trainable_params": params,
        "macro_metrics": macro_metrics,
        "per_category": results,
    })
    print(f"Verified {experiment_name} across all {len(results)} categories", flush=True)


if __name__ == "__main__":
    main()
