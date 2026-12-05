"""Frozen DINOv2 feature extraction, PatchCore normal memory bank, calibration, and disk caching."""

from __future__ import annotations

import gc
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .data import CategorySplit, Sample, load_image_tensor
from .utils import atomic_torch_save, canonical_sha256

LogFn = Callable[[str], None]


@dataclass
class CategoryCache:
    split: CategorySplit
    samples: tuple[Sample, ...]
    sample_index: dict[str, int]
    features: list[torch.Tensor]       # each: (C, G, G) fp16 (CPU or GPU)
    d_patch: list[torch.Tensor]        # each: (G, G) fp32 CPU
    d_smooth: list[torch.Tensor]       # each: (H, W) fp32 CPU
    memory_bank: torch.Tensor          # (M, C) fp32 CPU
    bank_source_indices: torch.Tensor  # (M,) int64 CPU mapping to sample_index
    calibration: dict[str, float]
    metadata: dict

    def indices(self, samples: tuple[Sample, ...] | list[Sample]) -> list[int]:
        return [self.sample_index[s.key] for s in samples]

    def move_features_to_device(self, device: torch.device) -> None:
        moved = []
        while self.features:
            feat = self.features.pop(0)
            moved.append(feat.to(device=device, dtype=torch.float16, non_blocking=False))
            del feat
        self.features = moved
        gc.collect()


class DinoV2Extractor:
    """Frozen DINOv2 ViT intermediate-layer patch feature extractor."""

    def __init__(self, dinov2_repo: str | Path, backbone_cfg: dict, device: torch.device):
        repo = Path(dinov2_repo)
        if not repo.is_dir():
            raise FileNotFoundError(f"Local DINOv2 repository not found: {repo}")
        self.model = torch.hub.load(
            str(repo),
            backbone_cfg["hub_model"],
            source="local",
            trust_repo=True,
            verbose=False,
        ).to(device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.layers = [int(v) for v in backbone_cfg["layers"]]
        self.grid_size = int(backbone_cfg["grid_size"])
        self.output_dim = int(backbone_cfg["output_dim"])
        self.use_fp16 = bool(backbone_cfg.get("autocast_fp16", True))
        self.device = device

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        batch = image.unsqueeze(0).to(self.device, non_blocking=False)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.use_fp16 and self.device.type == "cuda",
        ):
            outputs = self.model.get_intermediate_layers(
                batch, n=self.layers, reshape=False, norm=True
            )
        normalized = [F.normalize(val.float(), p=2, dim=-1, eps=1e-12) for val in outputs]
        merged = F.normalize(torch.cat(normalized, dim=-1), p=2, dim=-1, eps=1e-12)
        expected = (1, self.grid_size * self.grid_size, self.output_dim)
        if tuple(merged.shape) != expected:
            raise RuntimeError(f"Unexpected DINOv2 feature shape {tuple(merged.shape)} != {expected}")
        return (
            merged[0]
            .transpose(0, 1)
            .reshape(self.output_dim, self.grid_size, self.grid_size)
            .half()
            .cpu()
        )


def _restore_feature_fp32(feature: torch.Tensor, device: torch.device) -> torch.Tensor:
    val = feature.to(device=device, dtype=torch.float32, non_blocking=False)
    return F.normalize(val, p=2, dim=0, eps=1e-12)


@torch.no_grad()
def extract_all_features(
    cfg: dict,
    split: CategorySplit,
    device: torch.device,
    log: LogFn,
) -> tuple[tuple[Sample, ...], list[torch.Tensor], dict]:
    samples = split.all_samples
    extractor = DinoV2Extractor(cfg["paths"]["dinov2_repo"], cfg["backbone"], device)
    image_size = int(cfg["data"]["image_size"])
    features: list[torch.Tensor] = []
    started = time.perf_counter()
    for idx, sample in enumerate(samples, 1):
        img = load_image_tensor(sample.image_path, image_size)
        feat = extractor(img)
        if not torch.isfinite(feat).all():
            raise FloatingPointError(f"Non-finite DINOv2 feature encountered for {sample.key}")
        features.append(feat)
        if idx == 1 or idx % 20 == 0 or idx == len(samples):
            log(f"FEATURE {split.category} {idx}/{len(samples)} elapsed={time.perf_counter() - started:.1f}s")
    del extractor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    meta = {
        "n_images": len(samples),
        "shape_per_image": list(features[0].shape),
        "elapsed_sec": time.perf_counter() - started,
    }
    return samples, features, meta


@torch.no_grad()
def build_memory_bank(
    cfg: dict,
    split: CategorySplit,
    samples: tuple[Sample, ...],
    features: list[torch.Tensor],
    device: torch.device,
    log: LogFn,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    mb_cfg = cfg["memory_bank"]
    grid = int(cfg["backbone"]["grid_size"])
    dim = int(cfg["backbone"]["output_dim"])
    patches_per_img = grid * grid

    sample_index = {s.key: i for i, s in enumerate(samples)}
    bank_global_indices = [sample_index[s.key] for s in split.bank_fit]
    bank_features = [features[i] for i in bank_global_indices]

    n_total = len(bank_features) * patches_per_img
    n_candidates = min(n_total, int(mb_cfg["max_candidates"]))
    n_centers = max(1, int(round(n_total * float(mb_cfg["coreset_ratio"]))))
    n_centers = min(n_centers, n_candidates)

    rng = np.random.RandomState(int(mb_cfg["seed"]))
    if n_total > n_candidates:
        selected = np.sort(rng.choice(n_total, size=n_candidates, replace=False))
    else:
        selected = np.arange(n_total, dtype=np.int64)

    cand_dtype = torch.float16 if device.type == "cuda" else torch.float32
    candidates = torch.empty((n_candidates, dim), dtype=cand_dtype, device=device)
    candidate_sources = np.empty(n_candidates, dtype=np.int64)
    cursor = 0
    for local_img_idx, feat in enumerate(bank_features):
        lo, hi = local_img_idx * patches_per_img, (local_img_idx + 1) * patches_per_img
        left = int(np.searchsorted(selected, lo, side="left"))
        right = int(np.searchsorted(selected, hi, side="left"))
        if right <= left:
            continue
        local_pos = torch.from_numpy(selected[left:right] - lo).long()
        vecs = feat.reshape(dim, patches_per_img).transpose(0, 1)[local_pos]
        vecs = F.normalize(vecs.to(device=device, dtype=torch.float32), dim=1).to(cand_dtype)
        count = len(local_pos)
        candidates[cursor : cursor + count].copy_(vecs)
        candidate_sources[cursor : cursor + count] = bank_global_indices[local_img_idx]
        cursor += count
    if cursor != n_candidates:
        raise RuntimeError(f"Coreset candidate fill mismatch: {cursor} != {n_candidates}")

    chosen = torch.empty(n_centers, dtype=torch.long, device=device)
    min_dist = torch.full((n_candidates,), float("inf"), device=device)
    current = int(rng.randint(n_candidates))
    started = time.perf_counter()
    actual = n_centers

    for center_idx in range(n_centers):
        chosen[center_idx] = current
        sims = torch.mv(candidates, candidates[current])
        dists = (2.0 - 2.0 * sims.float()).clamp_min_(0.0)
        torch.minimum(min_dist, dists, out=min_dist)
        current = int(torch.argmax(min_dist).item())
        if float(min_dist[current]) <= 0.0:
            actual = center_idx + 1
            chosen = chosen[:actual]
            break
        if (center_idx + 1) % 1000 == 0 or center_idx + 1 == n_centers:
            log(f"CORESET {split.category} {center_idx + 1}/{n_centers} elapsed={time.perf_counter() - started:.1f}s")

    bank = F.normalize(candidates[chosen].float(), dim=1).contiguous().cpu()
    chosen_cpu = chosen.detach().cpu().numpy()
    bank_sources = torch.from_numpy(candidate_sources[chosen_cpu].copy())
    meta = {
        "n_total_patches": n_total,
        "n_candidates": n_candidates,
        "n_centers_actual": actual,
        "coreset_seed": int(mb_cfg["seed"]),
        "bank_sha256": hashlib.sha256(bank.numpy().tobytes()).hexdigest(),
        "elapsed_sec": time.perf_counter() - started,
    }
    del candidates, chosen, min_dist
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bank, bank_sources, meta


def _gaussian_kernel_1d(sigma: float, truncate: float, device: torch.device) -> torch.Tensor:
    radius = int(truncate * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * (x / sigma).square())
    return kernel / kernel.sum()


@torch.no_grad()
def smooth_patch_distance(
    patch_distance: torch.Tensor,
    image_size: int,
    device: torch.device,
    sigma: float = 4.0,
    truncate: float = 4.0,
) -> torch.Tensor:
    grid = patch_distance.shape[-1]
    val = F.interpolate(
        patch_distance.view(1, 1, grid, grid).to(device=device, dtype=torch.float32),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    kernel = _gaussian_kernel_1d(sigma, truncate, device)
    radius = kernel.numel() // 2
    val = F.pad(val, (radius, radius, 0, 0), mode="reflect")
    val = F.conv2d(val, kernel.view(1, 1, 1, -1))
    val = F.pad(val, (0, 0, radius, radius), mode="reflect")
    val = F.conv2d(val, kernel.view(1, 1, -1, 1))
    return val[0, 0].cpu()


@torch.no_grad()
def nearest_squared_distance(
    feature: torch.Tensor,
    bank: torch.Tensor,
    device: torch.device,
    exclude_mask: torch.Tensor | None = None,
    query_chunk: int = 256,
) -> torch.Tensor:
    dim, gh, gw = feature.shape
    query = _restore_feature_fp32(feature, device).reshape(dim, -1).transpose(0, 1)
    use_half = device.type == "cuda"
    q_mat = query.half() if use_half else query
    b_t = (bank.to(device).half() if use_half else bank.to(device).float()).transpose(0, 1).contiguous()
    if exclude_mask is not None:
        mask_dev = exclude_mask.to(device=device, dtype=torch.bool)
        if bool(mask_dev.all()):
            raise RuntimeError("Same-source exclusion masked out the entire memory bank")
    else:
        mask_dev = None

    output = torch.empty(query.shape[0], dtype=torch.float32, device=device)
    for start in range(0, query.shape[0], query_chunk):
        end = min(start + query_chunk, query.shape[0])
        sims = torch.mm(q_mat[start:end], b_t)
        dists = (2.0 - 2.0 * sims.float()).clamp_min_(0.0)
        if mask_dev is not None:
            dists.masked_fill_(mask_dev.unsqueeze(0), float("inf"))
        output[start:end] = dists.amin(dim=1)
    return output.reshape(gh, gw).cpu()


@torch.no_grad()
def score_and_calibrate(
    cfg: dict,
    split: CategorySplit,
    samples: tuple[Sample, ...],
    features: list[torch.Tensor],
    bank: torch.Tensor,
    bank_sources: torch.Tensor,
    device: torch.device,
    log: LogFn,
) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, float]]:
    mb_cfg = cfg["memory_bank"]
    image_size = int(cfg["data"]["image_size"])
    exclude_same = bool(mb_cfg.get("exclude_same_source", True))
    sample_index = {s.key: i for i, s in enumerate(samples)}
    bank_fit_set = {sample_index[s.key] for s in split.bank_fit}

    bank_dev = bank.to(device)
    d_patch: list[torch.Tensor] = []
    d_smooth: list[torch.Tensor] = []
    started = time.perf_counter()

    for idx, feat in enumerate(features):
        excl = (bank_sources == idx) if (exclude_same and idx in bank_fit_set) else None
        patch = nearest_squared_distance(feat, bank_dev, device, exclude_mask=excl)
        smooth = smooth_patch_distance(
            patch,
            image_size=image_size,
            device=device,
            sigma=float(mb_cfg["smooth_sigma"]),
            truncate=float(mb_cfg["gaussian_truncate"]),
        )
        d_patch.append(patch)
        d_smooth.append(smooth)
        if (idx + 1) == 1 or (idx + 1) % 30 == 0 or (idx + 1) == len(samples):
            log(f"SCORE {split.category} {idx + 1}/{len(samples)} elapsed={time.perf_counter() - started:.1f}s")

    calibration = _fit_distance_normalization(cfg, d_patch, d_smooth, sorted(bank_fit_set))
    del bank_dev
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return d_patch, d_smooth, calibration


def _fit_distance_normalization(
    cfg: dict,
    d_patch: list[torch.Tensor],
    d_smooth: list[torch.Tensor],
    bank_fit_indices: list[int],
) -> dict[str, float]:
    mb_cfg = cfg["memory_bank"]
    lo_q = float(mb_cfg["low_quantile"])
    hi_q = float(mb_cfg["high_quantile"])

    def quantiles(distances: list[torch.Tensor]) -> tuple[float, float]:
        values = np.concatenate([distances[i].numpy().ravel() for i in bank_fit_indices])
        low, high = np.quantile(values, [lo_q, hi_q], overwrite_input=True)
        return float(low), float(high)

    patch_low, patch_high = quantiles(d_patch)
    smooth_low, smooth_high = quantiles(d_smooth)
    calibration = {
        "v_low": smooth_low,
        "v_high": smooth_high,
        "patch_low": patch_low,
        "patch_high": patch_high,
        "exclude_same_source": float(bool(mb_cfg.get("exclude_same_source", True))),
    }
    if not (calibration["v_high"] > calibration["v_low"] and calibration["patch_high"] > calibration["patch_low"]):
        raise RuntimeError(f"Degenerate calibration quantiles: {calibration}")
    return calibration


def cache_fingerprint(cfg: dict) -> str:
    key_obj = {
        "category": cfg["data"]["category"],
        "image_size": cfg["data"]["image_size"],
        "normal_seed": cfg["data"]["normal_seed"],
        "bank_fraction": cfg["data"]["bank_fraction"],
        "backbone": cfg["backbone"],
        "memory_bank": cfg["memory_bank"],
    }
    return canonical_sha256(key_obj)[:16]


def get_or_build_cache(
    cfg: dict,
    split: CategorySplit,
    device: torch.device,
    log: LogFn,
    *,
    use_disk_cache: bool = True,
) -> CategoryCache:
    cache_dir = Path(cfg["paths"]["cache_dir"])
    fp = cache_fingerprint(cfg)
    cache_path = cache_dir / f"{split.category}_{fp}.pt"

    if use_disk_cache and cache_path.is_file():
        log(f"CACHE_LOAD {cache_path}")
        payload = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
        sample_keys_expected = [s.key for s in split.all_samples]
        if payload.get("sample_keys") == sample_keys_expected:
            sample_index = {s.key: i for i, s in enumerate(split.all_samples)}
            bank_fit_indices = [sample_index[s.key] for s in split.bank_fit]
            sources = set(payload["bank_source_indices"].tolist())
            if not sources or not sources.issubset(bank_fit_indices):
                raise RuntimeError(f"Cached memory bank includes sources outside bank_fit: {cache_path}")
            metadata = dict(payload["metadata"])
            calibration = payload["calibration"]
            if metadata.get("distance_normalization_source") != "bank_fit":
                calibration = _fit_distance_normalization(
                    cfg, payload["d_patch"], payload["d_smooth"], bank_fit_indices
                )
                metadata["distance_normalization_source"] = "bank_fit"
                log("DISTANCE_NORMALIZATION fitted on bank_fit using cached raw distances")
            return CategoryCache(
                split=split,
                samples=split.all_samples,
                sample_index=sample_index,
                features=payload["features"],
                d_patch=payload["d_patch"],
                d_smooth=payload["d_smooth"],
                memory_bank=payload["memory_bank"],
                bank_source_indices=payload["bank_source_indices"],
                calibration=calibration,
                metadata=metadata,
            )
        log(f"CACHE_STALE sample order mismatch at {cache_path}; rebuilding")

    samples, features, extraction_meta = extract_all_features(cfg, split, device, log)
    bank, bank_sources, bank_meta = build_memory_bank(cfg, split, samples, features, device, log)
    d_patch, d_smooth, calibration = score_and_calibrate(
        cfg, split, samples, features, bank, bank_sources, device, log
    )
    metadata = {
        "extraction": extraction_meta,
        "memory_bank": bank_meta,
        "cache_fingerprint": fp,
        "distance_normalization_source": "bank_fit",
    }
    cache = CategoryCache(
        split=split,
        samples=samples,
        sample_index={s.key: i for i, s in enumerate(samples)},
        features=features,
        d_patch=d_patch,
        d_smooth=d_smooth,
        memory_bank=bank,
        bank_source_indices=bank_sources,
        calibration=calibration,
        metadata=metadata,
    )
    if use_disk_cache:
        atomic_torch_save(
            cache_path,
            {
                "sample_keys": [s.key for s in samples],
                "features": features,
                "d_patch": d_patch,
                "d_smooth": d_smooth,
                "memory_bank": bank,
                "bank_source_indices": bank_sources,
                "calibration": calibration,
                "metadata": metadata,
            },
        )
        log(f"CACHE_SAVED {cache_path}")
    return cache


def normalized_dc_batch(
    cache: CategoryCache,
    indices: list[int],
    device: torch.device,
    clip_max: float = 1.5,
) -> torch.Tensor:
    lo, hi = cache.calibration["patch_low"], cache.calibration["patch_high"]
    raw = torch.stack([cache.d_patch[i] for i in indices]).unsqueeze(1).to(device=device, dtype=torch.float32)
    return ((raw - lo) / (hi - lo)).clamp_(0.0, float(clip_max))


def feature_batch(
    cache: CategoryCache,
    indices: list[int],
    device: torch.device,
    *,
    include_dc: bool = True,
    dc_clip_max: float = 1.5,
) -> torch.Tensor:
    raw = torch.stack([cache.features[i] for i in indices]).to(device=device, dtype=torch.float32)
    feat = F.normalize(raw, p=2, dim=1, eps=1e-12)
    if include_dc:
        dc = normalized_dc_batch(cache, indices, device, clip_max=dc_clip_max)
        return torch.cat((feat, dc), dim=1)
    return feat
