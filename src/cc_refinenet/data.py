"""MVTec AD dataset discovery, deterministic 3-fold unseen-defect splits, and 30% missing-label simulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .utils import half_up_count, sha256_arrays

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
STRUCTURE_8 = np.ones((3, 3), dtype=np.uint8)

# Fixed 3-fold defect-type leave-out protocol across all 15 MVTec AD categories.
FOLD_DEFECTS: dict[str, list[list[str]]] = {
    "bottle": [["broken_small"], ["contamination"], ["broken_large"]],
    "cable": [
        ["cut_inner_insulation", "cut_outer_insulation", "missing_wire"],
        ["bent_wire", "combined", "poke_insulation"],
        ["cable_swap", "missing_cable"],
    ],
    "capsule": [["crack", "squeeze"], ["scratch"], ["faulty_imprint", "poke"]],
    "carpet": [["color", "metal_contamination"], ["thread"], ["cut", "hole"]],
    "grid": [["bent", "thread"], ["broken"], ["glue", "metal_contamination"]],
    "hazelnut": [["crack"], ["hole"], ["cut", "print"]],
    "leather": [["color", "poke"], ["cut", "fold"], ["glue"]],
    "metal_nut": [["bent"], ["color", "flip"], ["scratch"]],
    "pill": [
        ["combined", "crack", "pill_type"],
        ["color", "faulty_imprint"],
        ["contamination", "scratch"],
    ],
    "screw": [
        ["scratch_neck"],
        ["manipulated_front", "thread_side"],
        ["scratch_head", "thread_top"],
    ],
    "tile": [["glue_strip", "rough"], ["oil"], ["crack", "gray_stroke"]],
    "toothbrush": [["__files_1_10__"], ["__files_11_20__"], ["__files_21_30__"]],
    "transistor": [["bent_lead", "misplaced"], ["cut_lead"], ["damaged_case"]],
    "wood": [["scratch"], ["color", "combined"], ["hole", "liquid"]],
    "zipper": [
        ["broken_teeth", "fabric_interior"],
        ["combined", "split_teeth", "squeezed_teeth"],
        ["fabric_border", "rough"],
    ],
}


@dataclass(frozen=True)
class Sample:
    key: str
    image_path: Path
    mask_path: Path | None
    defect_type: str
    anomalous: bool


@dataclass(frozen=True)
class CategorySplit:
    category: str
    bank_fit: tuple[Sample, ...]
    calib: tuple[Sample, ...]
    test_good: tuple[Sample, ...]
    defect_folds: tuple[tuple[Sample, ...], tuple[Sample, ...], tuple[Sample, ...]]

    @property
    def all_samples(self) -> tuple[Sample, ...]:
        values = (
            *self.bank_fit,
            *self.calib,
            *self.test_good,
            *self.defect_folds[0],
            *self.defect_folds[1],
            *self.defect_folds[2],
        )
        if len({sample.key for sample in values}) != len(values):
            raise RuntimeError(f"Duplicate sample keys detected in category '{self.category}'")
        return values

    def supervised_train(self, fold_id: int) -> tuple[Sample, ...]:
        return tuple(
            sample
            for idx, fold in enumerate(self.defect_folds)
            if idx != fold_id
            for sample in fold
        )

    def test(self, fold_id: int) -> tuple[Sample, ...]:
        return (*self.test_good, *self.defect_folds[fold_id])


@dataclass
class FoldData:
    fold_id: int
    train_samples: tuple[Sample, ...]
    train_indices: list[int]
    test_samples: tuple[Sample, ...]
    test_indices: list[int]
    clean_masks: np.ndarray
    noisy_masks: np.ndarray
    test_masks: np.ndarray
    clean_mask_sha256: str
    noisy_mask_sha256: str
    noise_metadata: dict


def _sorted_images(directory: Path) -> list[Path]:
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name,
    )


def discover_category(
    data_root: str | Path,
    category: str,
    normal_seed: int = 42,
    bank_fraction: float = 0.75,
) -> CategorySplit:
    root = Path(data_root)
    cat_root = root / category
    if not cat_root.is_dir():
        raise FileNotFoundError(f"Category directory not found: {cat_root}")
    if category not in FOLD_DEFECTS:
        raise ValueError(f"Unknown MVTec category '{category}'; expected one of {sorted(FOLD_DEFECTS)}")

    normal_samples = [
        Sample(f"{category}/train/good/{p.name}", p, None, "good", False)
        for p in _sorted_images(cat_root / "train" / "good")
    ]
    rng = np.random.RandomState(int(normal_seed))
    order = rng.permutation(len(normal_samples))
    n_bank = half_up_count(len(normal_samples), bank_fraction)
    bank_idx = {int(v) for v in order[:n_bank]}
    bank_fit = tuple(s for i, s in enumerate(normal_samples) if i in bank_idx)
    calib = tuple(s for i, s in enumerate(normal_samples) if i not in bank_idx)

    test_good = tuple(
        Sample(f"{category}/test/good/{p.name}", p, None, "good", False)
        for p in _sorted_images(cat_root / "test" / "good")
    )

    by_type: dict[str, tuple[Sample, ...]] = {}
    for defect_dir in sorted(p for p in (cat_root / "test").iterdir() if p.is_dir() and p.name != "good"):
        items = []
        for img_path in _sorted_images(defect_dir):
            mask_path = cat_root / "ground_truth" / defect_dir.name / f"{img_path.stem}_mask.png"
            if not mask_path.is_file():
                raise FileNotFoundError(f"Missing ground-truth mask: {mask_path}")
            items.append(
                Sample(f"{category}/test/{defect_dir.name}/{img_path.name}", img_path, mask_path, defect_dir.name, True)
            )
        by_type[defect_dir.name] = tuple(items)

    if category == "toothbrush":
        ordered = by_type["defective"]
        if len(ordered) != 30:
            raise ValueError(f"Expected 30 defective toothbrush images, found {len(ordered)}")
        folds = (ordered[:10], ordered[10:20], ordered[20:30])
    else:
        fold_spec = FOLD_DEFECTS[category]
        declared = {name for fold in fold_spec for name in fold}
        if declared != set(by_type):
            raise ValueError(
                f"Fold defect mismatch for '{category}': declared={sorted(declared)}, actual={sorted(by_type)}"
            )
        folds = tuple(
            tuple(sample for defect_type in fold for sample in by_type[defect_type])
            for fold in fold_spec
        )

    split = CategorySplit(category, bank_fit, calib, test_good, folds)  # type: ignore[arg-type]
    paths = [s.image_path.resolve() for s in split.all_samples]
    if len(paths) != len(set(paths)):
        raise ValueError(f"Image leakage detected across splits in '{category}'")
    return split


def load_image_tensor(path: Path, size: int = 518) -> torch.Tensor:
    with Image.open(path) as img:
        raw = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    tensor = torch.from_numpy(raw).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    tensor = F.interpolate(
        tensor, size=(size, size), mode="bilinear", align_corners=False, antialias=True
    ).squeeze(0)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def load_image_rgb_numpy(path: Path, size: int = 518) -> np.ndarray:
    """Return resized uint8 RGB image (H, W, 3) for physical contour extractors."""
    with Image.open(path) as img:
        resized = img.convert("RGB").resize((size, size), resample=Image.BILINEAR)
        return np.asarray(resized, dtype=np.uint8).copy()


def load_mask_numpy(sample: Sample, size: int = 518) -> np.ndarray:
    if sample.mask_path is None:
        return np.zeros((size, size), dtype=np.uint8)
    with Image.open(sample.mask_path) as img:
        raw = np.asarray(img.convert("L"), dtype=np.uint8).copy()
    tensor = torch.from_numpy(raw).view(1, 1, *raw.shape).float()
    resized = F.interpolate(tensor, size=(size, size), mode="nearest")[0, 0]
    return (resized.numpy() > 0).astype(np.uint8)


def sample_keys(samples: Iterable[Sample]) -> list[str]:
    return [sample.key for sample in samples]


def generate_missing_masks(
    clean_masks: np.ndarray,
    fold_id: int,
    selected_fraction: float = 0.30,
    erased_fraction: float = 0.30,
    seed_base: int = 42,
) -> tuple[np.ndarray, dict]:
    """Deterministic two-level structured missing-label simulation (component prefix or inward erosion)."""
    from scipy import ndimage

    clean = np.asarray(clean_masks, dtype=np.uint8)
    if clean.ndim != 3 or not np.all((clean == 0) | (clean == 1)):
        raise ValueError(f"Expected binary masks (N, H, W), got shape={clean.shape}")
    if np.any(clean.reshape(len(clean), -1).sum(axis=1) == 0):
        raise ValueError("Every supervised defect training mask must contain at least one positive pixel")

    rng = np.random.RandomState(int(seed_base) + int(fold_id))
    n_selected = half_up_count(len(clean), selected_fraction)
    selected = np.sort(rng.choice(len(clean), size=n_selected, replace=False))
    noisy = clean.copy()
    per_image: list[dict] = []

    for image_idx in selected:
        original = clean[image_idx].astype(bool)
        labels, count = ndimage.label(original, structure=STRUCTURE_8)
        n_pos = int(original.sum())
        target = half_up_count(n_pos, erased_fraction)
        if count >= 2:
            comp_ids = np.arange(1, count + 1, dtype=np.int64)
            rng.shuffle(comp_ids)
            sizes = np.asarray([(labels == cid).sum() for cid in comp_ids])
            cumulative = np.cumsum(sizes[:-1])
            best_k = int(np.argmin(np.abs(cumulative - target))) + 1
            erased_ids = comp_ids[:best_k]
            erase = np.isin(labels, erased_ids)
            mode = "component_prefix"
        else:
            depth = ndimage.distance_transform_cdt(original, metric="chessboard")
            coords = np.flatnonzero(original.ravel())
            tie_break = rng.random_sample(len(coords))
            order = np.lexsort((tie_break, depth.ravel()[coords]))
            erase = np.zeros_like(original)
            erase.ravel()[coords[order[:target]]] = True
            erased_ids = np.asarray([], dtype=np.int64)
            mode = "3x3_inward_erosion"

        noisy[image_idx][erase] = 0
        remaining = int(noisy[image_idx].sum())
        if remaining <= 0:
            raise RuntimeError(f"Missing-label noise erased all positives at image index {image_idx}")
        per_image.append(
            {
                "index": int(image_idx),
                "mode": mode,
                "components": int(count),
                "erased_component_ids": [int(v) for v in erased_ids],
                "positive_before": n_pos,
                "erased_pixels": int(erase.sum()),
                "positive_after": remaining,
            }
        )

    metadata = {
        "rng_seed": int(seed_base) + int(fold_id),
        "n_images": int(len(clean)),
        "n_selected": int(n_selected),
        "selected_indices": [int(v) for v in selected],
        "total_erased_pixels": int((clean.astype(bool) & ~noisy.astype(bool)).sum()),
        "per_image": per_image,
    }
    return noisy, metadata


def prepare_fold(
    split: CategorySplit,
    sample_index: dict[str, int],
    fold_id: int,
    image_size: int,
    noise_cfg: dict,
) -> FoldData:
    train_samples = split.supervised_train(fold_id)
    test_samples = split.test(fold_id)
    clean_masks = np.stack([load_mask_numpy(s, image_size) for s in train_samples])
    noisy_masks, noise_meta = generate_missing_masks(
        clean_masks,
        fold_id=fold_id,
        selected_fraction=float(noise_cfg["selected_image_fraction"]),
        erased_fraction=float(noise_cfg["erased_area_fraction"]),
        seed_base=int(noise_cfg["seed_base"]),
    )
    test_masks = np.stack([load_mask_numpy(s, image_size) for s in test_samples])
    train_names = sample_keys(train_samples)
    return FoldData(
        fold_id=int(fold_id),
        train_samples=train_samples,
        train_indices=[sample_index[s.key] for s in train_samples],
        test_samples=test_samples,
        test_indices=[sample_index[s.key] for s in test_samples],
        clean_masks=clean_masks,
        noisy_masks=noisy_masks,
        test_masks=test_masks,
        clean_mask_sha256=sha256_arrays([clean_masks], train_names),
        noisy_mask_sha256=sha256_arrays([noisy_masks], train_names),
        noise_metadata=noise_meta,
    )
