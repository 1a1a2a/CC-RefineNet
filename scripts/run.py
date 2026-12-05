#!/usr/bin/env python3
"""Main CLI entry point for running single-stage CC-RefineNet and ablation experiments."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch

from cc_refinenet.backbone import get_or_build_cache
from cc_refinenet.config import DEFAULT_CONFIG_PATH, load_config
from cc_refinenet.contours import get_or_build_contour_partitions
from cc_refinenet.data import discover_category, load_image_rgb_numpy, prepare_fold
from cc_refinenet.engine import run_unit
from cc_refinenet.utils import RunLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-stage CC-RefineNet or ablation experiments.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-disk-cache", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    overrides = list(args.overrides)
    if args.category is not None:
        overrides.append(f"data.category={args.category}")
    if args.folds is not None:
        overrides.append(f"data.folds={args.folds}")
    if args.seeds is not None:
        overrides.append(f"data.seeds={args.seeds}")
    if args.device is not None:
        overrides.append(f"runtime.device={args.device}")
    if args.name is not None:
        overrides.append(f"experiment_name={args.name}")

    cfg = load_config(args.config, overrides=overrides)
    category = cfg["data"]["category"]
    folds = [int(f) for f in cfg["data"]["folds"]]
    seeds = [int(s) for s in cfg["data"]["seeds"]]

    if args.dry_run:
        import yaml

        print(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        print(f"Planned units ({len(folds) * len(seeds)}): category={category}, folds={folds}, seeds={seeds}")
        return 0

    device = torch.device(cfg["runtime"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device '{device}' but CUDA is unavailable")

    log = RunLogger()
    log(
        f"SETUP exp={cfg['experiment_name']} mode={cfg['mode']} category={category} "
        f"folds={folds} seeds={seeds} device={device} cfg_sha={cfg['config_sha256'][:12]}"
    )

    split = discover_category(
        cfg["paths"]["data_root"],
        category,
        normal_seed=int(cfg["data"]["normal_seed"]),
        bank_fraction=float(cfg["data"]["bank_fraction"]),
    )
    cache = get_or_build_cache(cfg, split, device, log, use_disk_cache=not args.no_disk_cache)
    if args.cache_only:
        log(f"CACHE_ONLY_DONE category={category}")
        return 0
    if bool(cfg["runtime"].get("keep_features_on_gpu", False)) and device.type == "cuda":
        cache.move_features_to_device(device)
        gc.collect()

    img_size = int(cfg["data"]["image_size"])
    partitions = None
    partition_summary = None
    if cfg["mode"] == "cc_refinenet":
        partitions, partition_summary = get_or_build_contour_partitions(
            len(cache.samples),
            (img_size, img_size),
            cfg["contour"],
            category=category,
            cache_dir=cfg["paths"]["cache_dir"],
            rgb_loader=lambda idx: load_image_rgb_numpy(cache.samples[idx].image_path, img_size),
            log=log,
            use_disk_cache=not args.no_disk_cache,
        )
        log(
            f"CONTOURS_DONE method={partition_summary['method']} "
            f"mean_K={partition_summary['mean_regions']:.1f} max_K={partition_summary['max_regions']}"
        )

    for fold_id in folds:
        fold_data = prepare_fold(
            split,
            cache.sample_index,
            fold_id=fold_id,
            image_size=img_size,
            noise_cfg=cfg["noise"],
        )
        for seed in seeds:
            run_unit(
                cfg,
                cache,
                fold_data,
                seed,
                device,
                partitions=partitions,
                partition_summary=partition_summary,
                resume=not args.no_resume,
            )
        gc.collect()

    log("ALL_UNITS_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
