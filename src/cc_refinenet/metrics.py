"""Strict pixel-level anomaly segmentation metrics (Rec@1%FPR, Calib-Tau, P-AUROC, AUPRO)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.integrate import trapezoid
from sklearn.metrics import roc_auc_score

STRUCTURE_8 = np.ones((3, 3), dtype=np.uint8)


def recall_at_fpr(
    scores: np.ndarray,
    labels: np.ndarray,
    fpr_limit: float = 0.01,
) -> dict[str, float]:
    """Compute test-set ROC operating point recall at strict FPR <= fpr_limit."""
    values = np.asarray(scores, dtype=np.float32).ravel()
    truth = np.asarray(labels, dtype=bool).ravel()
    normal = values[~truth]
    anomaly = values[truth]
    if not len(normal) or not len(anomaly):
        raise ValueError("Both normal and anomalous pixels are required")

    threshold = float(np.quantile(normal, 1.0 - float(fpr_limit), method="higher"))
    actual_fpr = float(np.mean(normal > threshold))
    recall = float(np.mean(anomaly > threshold))
    if actual_fpr > float(fpr_limit) + 1e-12:
        raise RuntimeError(f"actual_fpr={actual_fpr:.8f} exceeded limit {fpr_limit}")
    return {
        "recall_at_1pct_fpr": recall,
        "tau_1pct": threshold,
        "actual_fpr": actual_fpr,
    }


def evaluate_at_calib_threshold(
    calib_normal_scores: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    fpr_limit: float = 0.01,
) -> dict[str, float]:
    """Evaluate deployable threshold estimated strictly on training-side calib normal images."""
    calib_vals = np.asarray(calib_normal_scores, dtype=np.float32).ravel()
    if not len(calib_vals):
        raise ValueError("calib_normal_scores cannot be empty")
    tau_calib = float(np.quantile(calib_vals, 1.0 - float(fpr_limit), method="higher"))

    values = np.asarray(test_scores, dtype=np.float32).ravel()
    truth = np.asarray(test_labels, dtype=bool).ravel()
    normal = values[~truth]
    anomaly = values[truth]
    return {
        "calib_tau_1pct": tau_calib,
        "calib_actual_fpr": float(np.mean(calib_vals > tau_calib)),
        "test_fpr_at_calib_tau": float(np.mean(normal > tau_calib)),
        "test_recall_at_calib_tau": float(np.mean(anomaly > tau_calib)),
    }


def aupro(
    score_maps: np.ndarray,
    label_maps: np.ndarray,
    fpr_limit: float = 0.30,
    num_thresholds: int = 512,
) -> float:
    """Standard AUPRO integrated over FPR in [0, fpr_limit] and normalized by fpr_limit."""
    scores = np.asarray(score_maps, dtype=np.float32)
    labels = np.asarray(label_maps, dtype=bool)
    if scores.shape != labels.shape or scores.ndim != 3:
        raise ValueError(f"Expected matching (N, H, W) arrays, got {scores.shape} vs {labels.shape}")

    normal = np.sort(scores[~labels].ravel())
    if normal.size == 0:
        raise ValueError("AUPRO requires normal pixels")

    regions: list[np.ndarray] = []
    for score_map, label_map in zip(scores, labels, strict=True):
        components, count = ndimage.label(label_map, structure=STRUCTURE_8)
        for cid in range(1, count + 1):
            regions.append(np.sort(score_map[components == cid].astype(np.float32)))
    if not regions:
        raise ValueError("AUPRO requires at least one anomalous connected component")

    quantiles = np.linspace(1.0, 1.0 - float(fpr_limit), int(num_thresholds))
    thresholds = np.unique(np.quantile(normal, quantiles))[::-1]
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    for threshold in thresholds:
        normal_pos = normal.size - np.searchsorted(normal, threshold, side="right")
        fpr = float(normal_pos / normal.size)
        pros = [
            float((region.size - np.searchsorted(region, threshold, side="right")) / region.size)
            for region in regions
        ]
        points.append((fpr, float(np.mean(pros))))

    points.sort(key=lambda item: (item[0], item[1]))
    collapsed: list[tuple[float, float]] = []
    for x, y in points:
        if collapsed and abs(collapsed[-1][0] - x) <= 1e-15:
            collapsed[-1] = (x, max(collapsed[-1][1], y))
        else:
            collapsed.append((x, y))

    xs = np.asarray([p[0] for p in collapsed], dtype=np.float64)
    ys = np.asarray([p[1] for p in collapsed], dtype=np.float64)
    if xs[-1] < fpr_limit:
        xs = np.append(xs, fpr_limit)
        ys = np.append(ys, ys[-1])
    elif xs[-1] > fpr_limit:
        y_end = np.interp(fpr_limit, xs, ys)
        keep = xs < fpr_limit
        xs = np.append(xs[keep], fpr_limit)
        ys = np.append(ys[keep], y_end)
    return float(trapezoid(ys, xs) / float(fpr_limit))


def evaluate_predictions(
    score_maps: np.ndarray,
    label_maps: np.ndarray,
    *,
    calib_normal_scores: np.ndarray | None = None,
    fpr_limit: float = 0.01,
    aupro_fpr_limit: float = 0.30,
    aupro_thresholds: int = 512,
) -> dict[str, float]:
    """Compute test-set ROC metrics and optional calib-threshold deployable metrics."""
    scores = np.asarray(score_maps, dtype=np.float32)
    labels = np.asarray(label_maps, dtype=np.uint8)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite prediction scores encountered during evaluation")
    operating = recall_at_fpr(scores, labels, fpr_limit=fpr_limit)
    result = {
        **operating,
        "p_auroc": float(roc_auc_score(labels.ravel(), scores.ravel())),
        "aupro": aupro(scores, labels, fpr_limit=aupro_fpr_limit, num_thresholds=aupro_thresholds),
    }
    if calib_normal_scores is not None:
        result.update(
            evaluate_at_calib_threshold(
                calib_normal_scores, scores, labels, fpr_limit=fpr_limit
            )
        )
    return result
