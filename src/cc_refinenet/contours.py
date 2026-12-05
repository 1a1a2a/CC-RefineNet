"""Full-image physical contour partitioning (SLICO, SLIC, Felzenszwalb, Watershed, Fixed Grid).

Each partition covers 100% of the image with K compact contour regions and computes vectorized
5-D contour geometry [rel_area, aspect, bbox_fill, cy, cx] for irregular mask pooling.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from scipy import ndimage
from skimage.segmentation import felzenszwalb, slic, watershed

from .utils import atomic_torch_save, canonical_sha256

CONTOUR_METHODS = {"slic_zero", "slic", "felzenszwalb", "watershed", "grid"}
RGB_CONTOUR_METHODS = {"slic_zero", "slic", "felzenszwalb", "watershed"}


@dataclass
class ContourPartition:
    """Compact representation of K irregular contour regions partitioning one image."""

    n_regions: int
    label_full: np.ndarray  # (H, W) uint16 in [0, K-1]
    label_grid: np.ndarray  # (G, G) int32 in [0, K-1]
    geometry: np.ndarray    # (K, 5) float32 [rel_area, aspect, bbox_fill, cy, cx]


def _relabel_contiguous(label_map: np.ndarray) -> tuple[np.ndarray, int]:
    """Map arbitrary integer labels to contiguous 0..K-1."""
    _, inv = np.unique(label_map, return_inverse=True)
    k = int(inv.max()) + 1
    return inv.reshape(label_map.shape).astype(np.uint16), k


def _region_geometry(label_grid: np.ndarray, n_regions: int) -> np.ndarray:
    """Compute vectorized 5-D region geometry [rel_area, aspect_ratio, fill_ratio, cy, cx]."""
    gh, gw = label_grid.shape
    ys, xs = np.indices((gh, gw), dtype=np.float32)
    flat_l = label_grid.ravel()
    counts = np.bincount(flat_l, minlength=n_regions).astype(np.float32)
    safe_cnt = np.maximum(counts, 1.0)

    cy = np.bincount(flat_l, weights=ys.ravel(), minlength=n_regions).astype(np.float32) / safe_cnt
    cx = np.bincount(flat_l, weights=xs.ravel(), minlength=n_regions).astype(np.float32) / safe_cnt

    y_min = np.full(n_regions, gh, dtype=np.int32)
    y_max = np.full(n_regions, -1, dtype=np.int32)
    x_min = np.full(n_regions, gw, dtype=np.int32)
    x_max = np.full(n_regions, -1, dtype=np.int32)
    ys_i = np.broadcast_to(np.arange(gh, dtype=np.int32)[:, None], (gh, gw)).ravel()
    xs_i = np.broadcast_to(np.arange(gw, dtype=np.int32)[None, :], (gh, gw)).ravel()
    np.minimum.at(y_min, flat_l, ys_i)
    np.maximum.at(y_max, flat_l, ys_i)
    np.minimum.at(x_min, flat_l, xs_i)
    np.maximum.at(x_max, flat_l, xs_i)

    bh = np.maximum(y_max - y_min + 1, 1).astype(np.float32)
    bw = np.maximum(x_max - x_min + 1, 1).astype(np.float32)
    rel_area = counts / float(gh * gw)
    aspect = np.clip(bw / bh, 0.1, 10.0) / 10.0
    fill = np.clip(counts / (bh * bw), 0.0, 1.0)
    return np.stack([rel_area, aspect, fill, cy / gh, cx / gw], axis=1).astype(np.float32)


def _pack_partition(label_raw: np.ndarray, pool_grid_size: int) -> ContourPartition:
    label_full, k = _relabel_contiguous(label_raw)
    label_grid = cv2.resize(
        label_full, (pool_grid_size, pool_grid_size), interpolation=cv2.INTER_NEAREST
    ).astype(np.int32)

    # Guarantee every contour region present in full resolution has >=1 cell in pooling grid.
    present = np.bincount(label_grid.ravel(), minlength=k)
    missing = np.flatnonzero(present == 0)
    if missing.size > 0:
        h, w = label_full.shape
        scale_y = pool_grid_size / float(h)
        scale_x = pool_grid_size / float(w)
        objects = ndimage.find_objects(label_full.astype(np.int32) + 1, max_label=k)
        for rid in missing:
            sl = objects[int(rid)]
            if sl is None:
                continue
            ly, lx = np.nonzero(label_full[sl] == rid)
            if ly.size == 0:
                continue
            gy = min(pool_grid_size - 1, int((float(ly.mean()) + sl[0].start) * scale_y))
            gx = min(pool_grid_size - 1, int((float(lx.mean()) + sl[1].start) * scale_x))
            label_grid[gy, gx] = int(rid)

    geom = _region_geometry(label_grid, k)
    return ContourPartition(
        n_regions=k,
        label_full=label_full,
        label_grid=label_grid,
        geometry=geom,
    )


def _rgb_lab_gradient(image_rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    grad_sq = np.zeros(lab.shape[:2], dtype=np.float32)
    for ch in range(3):
        gx = cv2.Scharr(lab[:, :, ch], cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(lab[:, :, ch], cv2.CV_32F, 0, 1)
        grad_sq += gx * gx + gy * gy
    mag = np.sqrt(grad_sq)
    scale = float(np.quantile(mag, 0.99)) + 1e-6
    return np.clip(mag / scale, 0.0, 1.0)


def _adjacent_pairs(label_map: np.ndarray, n_regions: int) -> tuple[np.ndarray, np.ndarray]:
    h_diff = label_map[:, :-1] != label_map[:, 1:]
    v_diff = label_map[:-1, :] != label_map[1:, :]
    a1 = label_map[:, :-1][h_diff].astype(np.int64)
    b1 = label_map[:, 1:][h_diff].astype(np.int64)
    a2 = label_map[:-1, :][v_diff].astype(np.int64)
    b2 = label_map[1:, :][v_diff].astype(np.int64)
    u = np.concatenate([a1, b1, a2, b2])
    v = np.concatenate([b1, a1, b2, a2])
    if u.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    uniq = np.unique(u * n_regions + v)
    return (uniq // n_regions).astype(np.int32), (uniq % n_regions).astype(np.int32)


def _cap_region_count(label_raw: np.ndarray, image_rgb: np.ndarray, max_regions: int) -> np.ndarray:
    """Merge smallest over-segmented regions into most similar neighbor when K > max_regions."""
    labels, k = _relabel_contiguous(label_raw)
    if k <= max_regions:
        return labels
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    flat_l = labels.ravel().astype(np.int32)
    counts = np.bincount(flat_l, minlength=k)
    mean_color = np.stack(
        [np.bincount(flat_l, weights=lab[:, :, c].ravel(), minlength=k) / np.maximum(counts, 1) for c in range(3)],
        axis=1,
    )
    rows, cols = _adjacent_pairs(labels.astype(np.int32), k)
    neighbors: list[list[int]] = [[] for _ in range(k)]
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        if r != c:
            neighbors[r].append(c)

    parent = np.arange(k, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    order = np.argsort(counts)
    remaining = k
    for rid in order.tolist():
        if remaining <= max_regions:
            break
        root = find(rid)
        cand_nbrs = {find(n) for n in neighbors[rid]} - {root}
        if not cand_nbrs:
            continue
        best_nbr = min(cand_nbrs, key=lambda n: float(np.sum((mean_color[root] - mean_color[n]) ** 2)))
        parent[root] = best_nbr
        remaining -= 1

    lut = np.array([find(i) for i in range(k)], dtype=np.int32)
    return lut[labels]


def extract_contour_partition(
    image_rgb: np.ndarray | None,
    image_shape: tuple[int, int],
    contour_cfg: dict,
) -> ContourPartition:
    """Partition an image into K irregular physical contour regions (or fixed grid for ablation)."""
    method = str(contour_cfg["method"])
    pool_grid = int(contour_cfg.get("pool_grid_size", 148))
    max_regions = int(contour_cfg.get("max_regions", 512))
    h, w = image_shape

    if method == "slic_zero":
        if image_rgb is None:
            raise ValueError("slic_zero contour partition requires image_rgb")
        labels = slic(
            image_rgb,
            n_segments=int(contour_cfg.get("n_segments", 512)),
            sigma=float(contour_cfg.get("sigma", 1.0)),
            slic_zero=True,
            start_label=0,
            channel_axis=-1,
        )
    elif method == "slic":
        if image_rgb is None:
            raise ValueError("slic contour partition requires image_rgb")
        labels = slic(
            image_rgb,
            n_segments=int(contour_cfg.get("n_segments", 512)),
            compactness=float(contour_cfg.get("compactness", 15.0)),
            sigma=float(contour_cfg.get("sigma", 1.0)),
            start_label=0,
            channel_axis=-1,
        )
    elif method == "felzenszwalb":
        if image_rgb is None:
            raise ValueError("felzenszwalb contour partition requires image_rgb")
        labels = felzenszwalb(
            image_rgb,
            scale=float(contour_cfg.get("fz_scale", 120.0)),
            sigma=float(contour_cfg.get("fz_sigma", 0.8)),
            min_size=int(contour_cfg.get("fz_min_size", 120)),
            channel_axis=-1,
        )
        labels = _cap_region_count(labels, image_rgb, max_regions=max_regions)
    elif method == "watershed":
        if image_rgb is None:
            raise ValueError("watershed contour partition requires image_rgb")
        grad = _rgb_lab_gradient(image_rgb)
        n_markers = int(contour_cfg.get("n_segments", 512))
        compactness = float(contour_cfg.get("ws_compactness", 0.001))
        labels = watershed(grad, markers=n_markers, compactness=compactness)
    elif method == "grid":
        grid_n = int(contour_cfg.get("grid_divisions", 22))
        y_edges = np.linspace(0, h, grid_n + 1, dtype=np.int32)
        x_edges = np.linspace(0, w, grid_n + 1, dtype=np.int32)
        labels = np.zeros((h, w), dtype=np.int32)
        cid = 0
        for iy in range(grid_n):
            for ix in range(grid_n):
                labels[y_edges[iy] : y_edges[iy + 1], x_edges[ix] : x_edges[ix + 1]] = cid
                cid += 1
    else:
        raise ValueError(f"Unsupported contour method '{method}'; expected one of {sorted(CONTOUR_METHODS)}")

    return _pack_partition(labels, pool_grid_size=pool_grid)


def get_or_build_contour_partitions(
    n_images: int,
    image_shape: tuple[int, int],
    contour_cfg: dict,
    *,
    category: str,
    cache_dir: str | Path | None = None,
    rgb_loader: Callable[[int], np.ndarray] | None = None,
    log: Callable[[str], None] | None = None,
    use_disk_cache: bool = True,
) -> tuple[list[ContourPartition], dict]:
    """Build or load cached physical contour partitions for all images in a category."""
    method = str(contour_cfg["method"])
    needs_rgb = method in RGB_CONTOUR_METHODS
    if needs_rgb and rgb_loader is None:
        raise ValueError(f"Contour method '{method}' requires rgb_loader")

    fp = canonical_sha256({"shape": list(image_shape), "contour": contour_cfg})[:16]
    cache_path = (
        Path(cache_dir) / f"contours_v2_{category}_{method}_{fp}.pt"
        if (cache_dir is not None and use_disk_cache)
        else None
    )
    if cache_path is not None and cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if len(payload.get("partitions", [])) == n_images:
            if log is not None:
                log(f"CONTOURS_CACHE_LOAD {cache_path.name}")
            return payload["partitions"], payload["summary"]

    started = time.perf_counter()

    def _compute_one(idx: int) -> ContourPartition:
        rgb = rgb_loader(idx) if needs_rgb and rgb_loader is not None else None
        return extract_contour_partition(rgb, image_shape, contour_cfg)

    n_workers = 4 if n_images >= 16 else 1
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            partitions = list(pool.map(_compute_one, range(n_images)))
        counts = [p.n_regions for p in partitions]
        if log is not None:
            log(
                f"CONTOURS {category} {n_images}/{n_images} method={method} "
                f"mean_K={float(np.mean(counts)):.1f} elapsed={time.perf_counter() - started:.1f}s"
            )
    else:
        partitions = []
        counts = []
        for idx in range(n_images):
            part = _compute_one(idx)
            partitions.append(part)
            counts.append(part.n_regions)
            if log is not None and (idx == 0 or (idx + 1) % 80 == 0 or (idx + 1) == n_images):
                log(f"CONTOURS {category} {idx + 1}/{n_images} method={method} K={part.n_regions}")

    summary = {
        "method": method,
        "n_images": n_images,
        "mean_regions": float(np.mean(counts)) if counts else 0.0,
        "min_regions": int(min(counts, default=0)),
        "max_regions": int(max(counts, default=0)),
        "elapsed_sec": time.perf_counter() - started,
        "counts_sha256": canonical_sha256(counts),
    }
    if cache_path is not None:
        atomic_torch_save(cache_path, {"partitions": partitions, "summary": summary})
        if log is not None:
            log(f"CONTOURS_CACHE_SAVED {cache_path.name}")
    return partitions, summary
