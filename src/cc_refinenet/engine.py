"""Training, checkpointing, and evaluation engine for single-stage CC-RefineNet."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .backbone import CategoryCache, feature_batch
from .contours import ContourPartition
from .data import FoldData, sample_keys
from .metrics import evaluate_predictions
from .model import CCRefineNet, count_parameters
from .utils import (
    RunLogger,
    append_jsonl,
    atomic_json,
    atomic_torch_save,
    atomic_yaml,
    capture_rng_state,
    now_iso,
    restore_rng_state,
    set_deterministic,
    sha256_state_dict,
)


def _unclipped_norm_distance(cache: CategoryCache, cache_idx: int, device: torch.device) -> torch.Tensor:
    """Calibrated unclipped normal-reference distance: (d_smooth - v_low) / (v_high - v_low)."""
    lo, hi = cache.calibration["v_low"], cache.calibration["v_high"]
    raw = cache.d_smooth[cache_idx].to(device=device, dtype=torch.float32)
    return (raw - lo) / (hi - lo)


def _neg_bce_with_hard_mining(
    z_neg: torch.Tensor,
    hard_neg_weight: float,
    hard_neg_fraction: float,
) -> torch.Tensor:
    z_flat = z_neg.reshape(-1)
    loss_all = F.binary_cross_entropy_with_logits(z_flat, torch.zeros_like(z_flat))
    if hard_neg_weight > 0.0 and z_flat.numel() > 0:
        k_hard = max(1, int(z_flat.numel() * hard_neg_fraction))
        top_vals, _ = torch.topk(z_flat, k=k_hard, largest=True, sorted=False)
        loss_hard = F.binary_cross_entropy_with_logits(top_vals, torch.zeros_like(top_vals))
        return (1.0 - hard_neg_weight) * loss_all + hard_neg_weight * loss_hard
    return loss_all


def pu_safe_loss(
    z_def: torch.Tensor,
    base_def: torch.Tensor,
    observed_mask: torch.Tensor,
    z_norm: torch.Tensor,
    *,
    hard_neg_weight: float = 0.50,
    hard_neg_fraction: float = 0.02,
    safe_bg_threshold: float = 0.85,
    same_img_neg_weight: float = 0.50,
    pos_loss_weight: float = 0.50,
    pu_mode: str = "base_threshold",
    self_trim_fraction: float = 0.10,
) -> tuple[torch.Tensor, float, float]:
    """PU-safe balanced BCE preventing image-level shortcuts while protecting missing defects.

    - Positives (y=1): observed defect pixels on defect images (O=1).
    - Negatives (y=0):
        (a) all pixels on normal training images (with top-k hard-negative mining), and
        (b) safe background pixels on defect images:
            * pu_mode='base_threshold': O=0 and base_def < safe_bg_threshold
            * pu_mode='self_trim': lowest (1 - self_trim_fraction) unlabeled logits
    - Ambiguous high-score unlabeled pixels on defect images are ignored so 30% missing
      defects are not falsely penalized as normal.
    """
    pos_mask = observed_mask > 0.5
    z_pos = z_def[pos_mask]
    loss_pos = F.binary_cross_entropy_with_logits(z_pos, torch.ones_like(z_pos))

    loss_neg_norm = _neg_bce_with_hard_mining(z_norm, hard_neg_weight, hard_neg_fraction)

    z_safe: torch.Tensor | None = None
    if same_img_neg_weight > 0.0:
        if pu_mode == "self_trim":
            u_mask = ~pos_mask
            if bool(u_mask.any()):
                z_u = z_def[u_mask]
                n_u = z_u.numel()
                n_keep = max(1, int(n_u * (1.0 - float(self_trim_fraction))))
                if n_keep < n_u:
                    _, keep_idx = torch.topk(z_u.detach(), k=n_keep, largest=False, sorted=False)
                    z_safe = z_u[keep_idx]
                else:
                    z_safe = z_u
        elif pu_mode == "base_threshold":
            safe_bg = (~pos_mask) & (base_def < float(safe_bg_threshold))
            if bool(safe_bg.any()):
                z_safe = z_def[safe_bg]
        else:
            raise ValueError(f"Unsupported pu_mode: {pu_mode}")

    if z_safe is not None:
        loss_neg_same = _neg_bce_with_hard_mining(z_safe, hard_neg_weight, hard_neg_fraction)
        loss_neg = (1.0 - same_img_neg_weight) * loss_neg_norm + same_img_neg_weight * loss_neg_same
        p_neg = float(
            0.5 * torch.sigmoid(z_norm.detach()).mean()
            + 0.5 * torch.sigmoid(z_safe.detach()).mean()
        )
    else:
        loss_neg = loss_neg_norm
        p_neg = float(torch.sigmoid(z_norm.detach()).mean())

    pos_w = float(pos_loss_weight)
    loss = pos_w * loss_pos + (1.0 - pos_w) * loss_neg
    p_pos = float(torch.sigmoid(z_pos.detach()).mean())
    return loss, p_pos, p_neg


@torch.no_grad()
def predict_maps(
    model: CCRefineNet,
    cache: CategoryCache,
    partitions: list[ContourPartition],
    indices: list[int],
    cfg: dict,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    use_dc = bool(cfg["model"]["use_dc_channel"])
    dc_clip = float(cfg["memory_bank"]["dc_clip_max"])
    maps = []
    for cache_idx in indices:
        feat = feature_batch(cache, [cache_idx], device, include_dc=use_dc, dc_clip_max=dc_clip)
        base_d = _unclipped_norm_distance(cache, cache_idx, device)
        part = partitions[cache_idx]
        reg_logits = model.forward_regions(feat, part)
        pixel_map = model.compose_pixel_map(reg_logits, base_d, part)
        maps.append(pixel_map.float().cpu().numpy())
    return np.stack(maps)


def run_patchcore_baseline(
    cfg: dict,
    cache: CategoryCache,
    fold: FoldData,
    seed: int,
) -> dict[str, Any]:
    """Evaluate frozen DINOv2 + PatchCore normal memory bank without any trainable module."""
    category = cache.split.category
    run_dir = (
        Path(cfg["paths"]["output_dir"])
        / str(cfg["experiment_name"])
        / category
        / f"fold{fold.fold_id}_seed{seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_yaml(run_dir / "config_resolved.yaml", cfg)
    log = RunLogger(run_dir / "train.log")
    log(f"START exp={cfg['experiment_name']} mode=patchcore_baseline cat={category} fold={fold.fold_id} seed={seed}")

    lo, hi = cache.calibration["v_low"], cache.calibration["v_high"]
    test_maps = np.stack([(cache.d_smooth[i].numpy() - lo) / (hi - lo) for i in fold.test_indices])
    calib_indices = cache.indices(cache.split.calib)
    calib_maps = np.stack([(cache.d_smooth[i].numpy() - lo) / (hi - lo) for i in calib_indices])
    metrics = evaluate_predictions(
        test_maps,
        fold.test_masks,
        calib_normal_scores=calib_maps,
        fpr_limit=float(cfg["metrics"]["fpr"]),
        aupro_fpr_limit=float(cfg["metrics"]["aupro_fpr_limit"]),
        aupro_thresholds=int(cfg["metrics"]["aupro_thresholds"]),
    )
    result = {
        "created_at": now_iso(),
        "experiment_name": cfg["experiment_name"],
        "mode": "patchcore_baseline",
        "config_sha256": cfg["config_sha256"],
        "category": category,
        "fold_id": fold.fold_id,
        "seed": seed,
        "calibration": cache.calibration,
        "distance_normalization_source": cache.metadata.get("distance_normalization_source"),
        "backbone": cfg["backbone"]["hub_model"],
        "input_size": cfg["data"]["image_size"],
        "train_samples": sample_keys(fold.train_samples),
        "test_samples": sample_keys(fold.test_samples),
        "clean_mask_sha256": fold.clean_mask_sha256,
        "noisy_mask_sha256": fold.noisy_mask_sha256,
        "cc_refinenet": {"parameters": {"total": 0, "trainable": 0}},
        "metrics": metrics,
    }
    atomic_json(run_dir / "result.json", result)
    log(
        f"DONE exp={cfg['experiment_name']} cat={category} params=0 "
        f"Rec@1%FPR={metrics['recall_at_1pct_fpr']:.4f} "
        f"CalibRec={metrics['test_recall_at_calib_tau']:.4f} "
        f"CalibFPR={metrics['test_fpr_at_calib_tau']:.4f} "
        f"P-AUROC={metrics['p_auroc']:.4f} AUPRO={metrics['aupro']:.4f}"
    )
    return result


def run_unit(
    cfg: dict,
    cache: CategoryCache,
    fold: FoldData,
    seed: int,
    device: torch.device,
    *,
    partitions: list[ContourPartition] | None = None,
    partition_summary: dict[str, Any] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Train and evaluate single-stage CC-RefineNet (or PatchCore baseline) on one unit."""
    if cfg["mode"] == "patchcore_baseline":
        return run_patchcore_baseline(cfg, cache, fold, seed)

    if partitions is None or partition_summary is None:
        raise ValueError("Contour partitions are required for mode='cc_refinenet'")

    tr_cfg = cfg["train"]
    category = cache.split.category
    run_dir = (
        Path(cfg["paths"]["output_dir"])
        / str(cfg["experiment_name"])
        / category
        / f"fold{fold.fold_id}_seed{seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_yaml(run_dir / "config_resolved.yaml", cfg)
    log = RunLogger(run_dir / "train.log")

    epochs_total = int(tr_cfg["epochs"])
    use_dc = bool(cfg["model"]["use_dc_channel"])
    dc_clip = float(cfg["memory_bank"]["dc_clip_max"])
    hard_neg_w = float(tr_cfg["hard_neg_weight"])
    hard_neg_frac = float(tr_cfg["hard_neg_fraction"])
    safe_bg_thr = float(tr_cfg["safe_bg_threshold"])
    same_img_neg_w = float(tr_cfg["same_img_neg_weight"])
    pos_loss_w = float(tr_cfg["pos_loss_weight"])
    pu_mode = str(tr_cfg["pu_mode"])
    self_trim_frac = float(tr_cfg["self_trim_fraction"])
    l2_reg = float(tr_cfg["residual_l2_weight"])
    ckpt_interval = max(1, int(cfg["runtime"].get("checkpoint_interval", 5)))

    log(
        f"START exp={cfg['experiment_name']} mode=cc_refinenet cat={category} "
        f"fold={fold.fold_id} seed={seed} contour={partition_summary['method']} "
        f"mean_K={partition_summary['mean_regions']:.1f}"
    )

    set_deterministic(seed, strict=bool(cfg["runtime"]["deterministic"]))
    model = CCRefineNet.from_config(cfg).to(device)
    init_sha = sha256_state_dict(model.state_dict())

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_total)
    normal_indices = cache.indices(cache.split.bank_fit)

    weights_dir = run_dir / "weights"
    ckpt_path = weights_dir / "checkpoint.pt"
    best_path = weights_dir / "best_train_loss.pt"
    last_path = weights_dir / "last.pt"
    history_path = run_dir / "train_history.jsonl"

    start_epoch = 1
    best_loss = float("inf")
    history: list[dict[str, Any]] = []

    if resume and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("config_sha256") != cfg["config_sha256"]:
            raise RuntimeError(f"Checkpoint config mismatch at {ckpt_path}")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        restore_rng_state(ckpt["rng_state"])
        history = list(ckpt["history"])
        best_loss = float(ckpt["best_train_loss"])
        start_epoch = int(ckpt["epoch"]) + 1
        log(f"RESUME from_epoch={start_epoch}/{epochs_total}")
    elif history_path.is_file():
        history_path.unlink()

    started_all = time.perf_counter()
    for epoch in range(start_epoch, epochs_total + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        model.train()
        rng = np.random.RandomState(int(seed) * 10000 + epoch)
        order = rng.permutation(len(fold.train_indices))
        norm_perm = rng.permutation(len(normal_indices))

        loss_sum = 0.0
        p_pos_sum = 0.0
        p_neg_sum = 0.0
        steps = 0

        for step_idx, local_raw in enumerate(order):
            local_idx = int(local_raw)
            def_cache_idx = fold.train_indices[local_idx]
            norm_cache_idx = normal_indices[int(norm_perm[step_idx % len(norm_perm)])]

            feat_def = feature_batch(cache, [def_cache_idx], device, include_dc=use_dc, dc_clip_max=dc_clip)
            base_def = _unclipped_norm_distance(cache, def_cache_idx, device)
            part_def = partitions[def_cache_idx]
            obs_mask = torch.from_numpy(fold.noisy_masks[local_idx]).to(device=device, dtype=torch.float32)

            feat_norm = feature_batch(cache, [norm_cache_idx], device, include_dc=use_dc, dc_clip_max=dc_clip)
            base_norm = _unclipped_norm_distance(cache, norm_cache_idx, device)
            part_norm = partitions[norm_cache_idx]

            optimizer.zero_grad(set_to_none=True)
            reg_def = model.forward_regions(feat_def, part_def)
            z_def = model.compose_pixel_map(reg_def, base_def, part_def)

            reg_norm = model.forward_regions(feat_norm, part_norm)
            z_norm = model.compose_pixel_map(reg_norm, base_norm, part_norm)

            loss, p_pos, p_neg = pu_safe_loss(
                z_def,
                base_def,
                obs_mask,
                z_norm,
                hard_neg_weight=hard_neg_w,
                hard_neg_fraction=hard_neg_frac,
                safe_bg_threshold=safe_bg_thr,
                same_img_neg_weight=same_img_neg_w,
                pos_loss_weight=pos_loss_w,
                pu_mode=pu_mode,
                self_trim_fraction=self_trim_frac,
            )
            if l2_reg > 0.0:
                loss = loss + l2_reg * (reg_def.square().mean() + reg_norm.square().mean())

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch={epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            loss_sum += float(loss.detach())
            p_pos_sum += p_pos
            p_neg_sum += p_neg
            steps += 1

        scheduler.step()
        elapsed = time.perf_counter() - t0
        vram_mb = float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0
        rec = {
            "epoch": epoch,
            "loss": loss_sum / max(steps, 1),
            "p_pos": p_pos_sum / max(steps, 1),
            "p_neg": p_neg_sum / max(steps, 1),
            "lr": float(scheduler.get_last_lr()[0]),
            "sec": elapsed,
            "peak_vram_mb": vram_mb,
        }
        history.append(rec)
        append_jsonl(history_path, rec)

        if rec["loss"] < best_loss:
            best_loss = rec["loss"]
            atomic_torch_save(best_path, model.state_dict())

        if epoch % ckpt_interval == 0 or epoch == epochs_total:
            atomic_torch_save(
                ckpt_path,
                {
                    "saved_at": now_iso(),
                    "config_sha256": cfg["config_sha256"],
                    "fold_id": fold.fold_id,
                    "seed": seed,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "rng_state": capture_rng_state(),
                    "best_train_loss": best_loss,
                    "history": history,
                },
            )
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs_total:
            log(
                f"EPOCH {category} {epoch:02d}/{epochs_total:02d} "
                f"L={rec['loss']:.4f} p+={rec['p_pos']:.3f} p-={rec['p_neg']:.3f} sec={elapsed:.2f}"
            )

    atomic_torch_save(last_path, model.state_dict())
    if tr_cfg["eval_checkpoint"] == "best_train_loss" and best_path.is_file():
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True), strict=True)

    test_maps = predict_maps(model, cache, partitions, fold.test_indices, cfg, device)
    calib_maps = predict_maps(model, cache, partitions, cache.indices(cache.split.calib), cfg, device)
    metrics = evaluate_predictions(
        test_maps,
        fold.test_masks,
        calib_normal_scores=calib_maps,
        fpr_limit=float(cfg["metrics"]["fpr"]),
        aupro_fpr_limit=float(cfg["metrics"]["aupro_fpr_limit"]),
        aupro_thresholds=int(cfg["metrics"]["aupro_thresholds"]),
    )

    params = count_parameters(model)
    result = {
        "created_at": now_iso(),
        "experiment_name": cfg["experiment_name"],
        "mode": "cc_refinenet",
        "config_sha256": cfg["config_sha256"],
        "category": category,
        "fold_id": fold.fold_id,
        "seed": seed,
        "device": str(device),
        "calibration": cache.calibration,
        "distance_normalization_source": cache.metadata.get("distance_normalization_source"),
        "backbone": cfg["backbone"]["hub_model"],
        "input_size": cfg["data"]["image_size"],
        "contours": partition_summary,
        "train_samples": sample_keys(fold.train_samples),
        "test_samples": sample_keys(fold.test_samples),
        "clean_mask_sha256": fold.clean_mask_sha256,
        "noisy_mask_sha256": fold.noisy_mask_sha256,
        "cc_refinenet": {
            "parameters": params,
            "init_sha256": init_sha,
            "epochs_completed": len(history),
            "last_epoch": history[-1] if history else None,
            "elapsed_sec": time.perf_counter() - started_all,
            "weights_last": str(last_path),
            "weights_best": str(best_path) if best_path.is_file() else None,
            "checkpoint": str(ckpt_path),
        },
        "metrics": metrics,
    }
    atomic_json(run_dir / "result.json", result)

    log(
        f"DONE exp={cfg['experiment_name']} cat={category} params={params['trainable']} "
        f"Rec@1%FPR={metrics['recall_at_1pct_fpr']:.4f} "
        f"CalibRec={metrics['test_recall_at_calib_tau']:.4f} "
        f"CalibFPR={metrics['test_fpr_at_calib_tau']:.4f} "
        f"P-AUROC={metrics['p_auroc']:.4f} AUPRO={metrics['aupro']:.4f}"
    )

    del model, test_maps, calib_maps
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
