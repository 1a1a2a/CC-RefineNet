"""Shared data and evaluation protocol for the supervised baseline entry points."""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cc_refinenet.config import DEFAULT_CONFIG_PATH, load_config
from cc_refinenet.data import FOLD_DEFECTS, CategorySplit, FoldData, Sample, discover_category, prepare_fold
from cc_refinenet.metrics import evaluate_predictions
from cc_refinenet.utils import (
    RunLogger,
    atomic_json,
    atomic_torch_save,
    atomic_yaml,
    canonical_sha256,
    capture_rng_state,
    restore_rng_state,
    set_deterministic,
)


def baseline_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--category", required=True, choices=FOLD_DEFECTS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-resume", action="store_true")
    return parser


def prepare_category(config: Path, category: str) -> tuple[dict, CategorySplit, FoldData]:
    cfg = load_config(config, overrides=[f"data.category={category}"])
    data = cfg["data"]
    noise = cfg["noise"]
    metrics = cfg["metrics"]
    if (
        (data["normal_seed"], data["bank_fraction"], data["image_size"]) != (42, 0.75, 518)
        or data["folds"] != [0]
        or data["seeds"] != [42]
        or (noise["selected_image_fraction"], noise["erased_area_fraction"], noise["seed_base"]) != (0.30, 0.30, 42)
        or (metrics["fpr"], metrics["aupro_fpr_limit"], metrics["aupro_thresholds"]) != (0.01, 0.30, 512)
    ):
        raise ValueError("Configuration does not match the fixed MVTec AD experiment protocol")

    set_deterministic(42, strict=False)
    split = discover_category(cfg["paths"]["data_root"], category, data["normal_seed"], data["bank_fraction"])
    sample_index = {sample.key: i for i, sample in enumerate(split.all_samples)}
    fold = prepare_fold(split, sample_index, fold_id=0, image_size=data["image_size"], noise_cfg=noise)
    return cfg, split, fold


class TrainingImages(Dataset):
    """Whole-image RGB training inputs aligned with the shared noisy masks."""

    def __init__(self, normal: tuple[Sample, ...], defects: tuple[Sample, ...], masks: np.ndarray, size: tuple[int, int]):
        if len(defects) != len(masks):
            raise ValueError("Training anomaly images and masks differ in count")
        self.normal_count = len(normal)
        self.samples = (*normal, *defects)
        self.masks = masks
        self.size = size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, int]:
        sample = self.samples[index]
        image = resize_rgb(sample, self.size)
        if index < self.normal_count:
            mask = np.zeros(self.size, dtype=np.uint8)
        else:
            height, width = self.size
            native_mask = Image.fromarray(self.masks[index - self.normal_count])
            mask = np.array(native_mask.resize((width, height), Image.Resampling.NEAREST))
        return image, mask, int(sample.anomalous)


def resize_rgb(sample: Sample, size: tuple[int, int]) -> np.ndarray:
    height, width = size
    with Image.open(sample.image_path) as handle:
        return np.array(handle.convert("RGB").resize((width, height), Image.Resampling.BILINEAR))


def stage_copy_paste_inputs(run: BaselineRun, archive: Path) -> tuple[Path, list, list]:
    edge = run.cfg["data"]["image_size"]
    images = TrainingImages(run.split.bank_fit, run.fold.train_samples, run.fold.noisy_masks, (edge, edge))
    staging = run.directory / "training_inputs"
    normal_rows, defect_rows = [], []
    grayscale = run.split.category in {"zipper", "screw", "grid"}
    with ZipFile(archive) as foreground:
        for index, (rgb, mask, label) in enumerate(images):
            sample = images.samples[index]
            image_path = staging / sample.key
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.fromarray(rgb)
            if grayscale:
                image = image.convert("L")
            image.save(image_path)
            if label:
                mask_path = image_path.with_name(f"{image_path.stem}_mask.png")
                Image.fromarray(mask * 255).save(mask_path)
                defect_rows.append((str(image_path), 1, str(mask_path)))
            else:
                foreground_name = f"fg_mask/{run.split.category}/{image_path.name}"
                foreground_path = staging / foreground_name
                foreground_path.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(io.BytesIO(foreground.read(foreground_name))) as item:
                    item.convert("L").resize((edge, edge), Image.Resampling.NEAREST).save(foreground_path)
                normal_rows.append((str(image_path), 0, None))
    return staging, normal_rows, defect_rows


@torch.no_grad()
def aligned_maps(prediction: torch.Tensor, size: int) -> np.ndarray:
    if prediction.ndim != 4 or prediction.shape[1] != 1:
        raise ValueError(f"Expected scores with shape (N, 1, H, W), got {tuple(prediction.shape)}")
    return F.interpolate(prediction.float(), size=(size, size), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()


class BaselineRun:
    def __init__(self, name: str, cfg: dict, split: CategorySplit, fold: FoldData, settings: dict):
        self.name = name
        self.cfg = cfg
        self.split = split
        self.fold = fold
        self.settings = settings
        self.directory = Path(cfg["paths"]["output_dir"]) / name / split.category / "fold0_seed42"
        self.weights = self.directory / "weights"
        self.log = RunLogger(self.directory / "train.log")
        self._lock = (self.directory / ".run.lock").open("a")
        fcntl.flock(self._lock, fcntl.LOCK_EX)
        locked = {
            "experiment_name": name,
            "category": split.category,
            "data": cfg["data"],
            "data_root": cfg["paths"]["data_root"],
            "noise": cfg["noise"],
            "metrics": cfg["metrics"],
            "baseline": settings,
            "noisy_mask_sha256": fold.noisy_mask_sha256,
        }
        self.config_sha256 = canonical_sha256(locked)
        config_path = self.directory / "config_resolved.yaml"
        if config_path.exists():
            previous = yaml.safe_load(config_path.read_text())
            if previous["config_sha256"] != self.config_sha256:
                raise ValueError(f"Incompatible configuration already exists at {config_path}")
        atomic_yaml(config_path, {**locked, "config_sha256": self.config_sha256})

    def completed(self, resume: bool) -> bool:
        path = self.directory / "result.json"
        if not resume or not path.is_file():
            return False
        result = json.loads(path.read_text())
        if (
            result["config_sha256"] != self.config_sha256
            or result["noisy_mask_sha256"] != self.fold.noisy_mask_sha256
            or result["epochs_completed"] != self.settings["epochs"]
        ):
            raise ValueError(f"Incompatible completed result at {path}")
        for weight in ("last.pt", "best_train_loss.pt", "checkpoint.pt"):
            if not (self.weights / weight).is_file():
                raise FileNotFoundError(self.weights / weight)
        self.log(f"ALREADY_COMPLETE {self.name} {self.split.category}")
        return True

    def train_epochs(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_epoch: Callable[[int], float],
        resume: bool,
        *,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        dataset: Dataset | None = None,
    ) -> None:
        epochs = self.settings["epochs"]
        checkpoint_path = self.weights / "checkpoint.pt"
        start_epoch = 0
        best_loss = math.inf
        self.log(f"START {self.name} {self.split.category} mask_sha={self.fold.noisy_mask_sha256}")
        if resume and checkpoint_path.is_file():
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if checkpoint["config_sha256"] != self.config_sha256:
                raise ValueError(f"Incompatible checkpoint {checkpoint_path}")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(checkpoint["scheduler"])
            if dataset is not None:
                dataset.load_state_dict(checkpoint["dataset"])
            restore_rng_state(checkpoint["rng"])
            start_epoch = checkpoint["epoch"]
            best_loss = checkpoint["best_loss"]
            self.log(f"RESUME {self.name} {self.split.category} after {start_epoch}/{epochs} epochs")

        for epoch in range(start_epoch, epochs):
            started = time.perf_counter()
            loss = train_epoch(epoch)
            if not math.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}")
            if scheduler is not None:
                scheduler.step()
            if loss < best_loss:
                best_loss = loss
                atomic_torch_save(self.weights / "best_train_loss.pt", model.state_dict())
            if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
                atomic_torch_save(checkpoint_path, {
                    "epoch": epoch + 1,
                    "config_sha256": self.config_sha256,
                    "best_loss": best_loss,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "dataset": dataset.state_dict() if dataset is not None else None,
                    "rng": capture_rng_state(),
                })
            self.log(f"EPOCH {self.split.category} {epoch + 1}/{epochs} loss={loss:.6f} sec={time.perf_counter() - started:.2f}")

        atomic_torch_save(self.weights / "last.pt", model.state_dict())

    def save_result(
        self,
        test_maps: np.ndarray,
        calib_maps: np.ndarray,
        trainable_params: int,
        *,
        score_formula: str | None = None,
    ) -> None:
        size = self.cfg["data"]["image_size"]
        for maps, expected in ((test_maps, len(self.fold.test_samples)), (calib_maps, len(self.split.calib))):
            if maps.shape != (expected, size, size) or maps.dtype != np.float32:
                raise ValueError(f"Invalid evaluation maps {maps.shape} {maps.dtype}")
            if not np.isfinite(maps).all():
                raise ValueError("Evaluation maps contain non-finite scores")

        metrics_cfg = self.cfg["metrics"]
        metrics = evaluate_predictions(
            test_maps,
            self.fold.test_masks,
            calib_normal_scores=calib_maps,
            fpr_limit=metrics_cfg["fpr"],
            aupro_fpr_limit=metrics_cfg["aupro_fpr_limit"],
            aupro_thresholds=metrics_cfg["aupro_thresholds"],
        )
        atomic_json(self.directory / "result.json", {
            "experiment_name": self.name,
            "mode": "supervised_baseline",
            "category": self.split.category,
            "seed": 42,
            "fold_id": 0,
            "config_sha256": self.config_sha256,
            "noisy_mask_sha256": self.fold.noisy_mask_sha256,
            "epochs_completed": self.settings["epochs"],
            "trainable_params": trainable_params,
            "backbone": self.settings["backbone"],
            "input_size": self.settings["input_size"],
            **({"score_formula": score_formula} if score_formula else {}),
            "metrics": metrics,
        })
        self.log(
            f"DONE {self.name} {self.split.category} params={trainable_params} "
            f"Rec@1%FPR={metrics['recall_at_1pct_fpr']:.4f} "
            f"CalibRec={metrics['test_recall_at_calib_tau']:.4f} "
            f"CalibFPR={metrics['test_fpr_at_calib_tau']:.4f} "
            f"P-AUROC={metrics['p_auroc']:.4f} AUPRO={metrics['aupro']:.4f}"
        )
