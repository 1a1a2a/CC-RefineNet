#!/usr/bin/env python3
"""Run the JIMS SuperSimpleNet supervised preset on the shared MVTec AD split."""

from __future__ import annotations

import subprocess
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from baseline_protocol import (
    PROJECT_ROOT,
    BaselineRun,
    TrainingImages,
    aligned_maps,
    baseline_parser,
    prepare_category,
    resize_rgb,
)


def main() -> None:
    parser = baseline_parser(__doc__)
    parser.add_argument("--preset", required=True, choices=["sensum-supervised-256"])
    args = parser.parse_args()
    upstream = PROJECT_ROOT / "baselines" / "SuperSimpleNet"
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    sys.path.insert(0, str(upstream))
    from common.loss import focal_loss
    from model.supersimplenet import SuperSimpleNet

    protocol, split, fold = prepare_category(args.config, args.category)
    device = torch.device(args.device)
    size = (256, 256)
    settings = {
        "dt": (3, 2),
        "dilate": 7,
        "backbone": "wide_resnet50_2",
        "layers": ["layer2", "layer3"],
        "patch_size": 3,
        "noise": True,
        "perlin": True,
        "no_anomaly": "empty",
        "bad": True,
        "overlap": False,
        "adapt_cls_feat": False,
        "noise_std": 0.015,
        "perlin_thr": 0.6,
        "batch": 32,
        "epochs": 300,
        "flips": True,
        "seg_lr": 0.0002,
        "dec_lr": 0.0002,
        "adapt_lr": 0.0001,
        "gamma": 0.4,
        "stop_grad": False,
        "clip_grad": True,
    }
    run = BaselineRun("baseline_supersimplenet", protocol, split, fold, {
        "upstream": "blaz-r/SuperSimpleNet",
        "revision": revision,
        "preset": args.preset,
        "backbone": settings["backbone"],
        "input_size": list(size),
        "epochs": settings["epochs"],
        "optimizer": "AdamW",
        "device": str(device),
        "score_transform": "sigmoid with no evaluation-set min-max normalization",
        "upstream_config": settings,
    })
    if run.completed(not args.no_resume):
        return
    normalize = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class BalancedTrainingImages(Dataset):
        """Sensum's positive flips and inverse-frequency sampling of normal images."""

        def __init__(self):
            self.raw = TrainingImages(split.bank_fit, fold.train_samples, fold.noisy_masks, (518, 518))
            self.num_normal = len(split.bank_fit)
            self.num_defects = len(fold.train_samples)
            self.positive_count = self.num_defects * 4
            self.frequency = np.zeros(self.num_normal, dtype=np.float64)
            self.normal_order = self.sample_normal_images()
            self.prepared = {}

        def sample_normal_images(self):
            replace = self.positive_count > self.num_normal
            probability = None
            if self.frequency.max() > 0:
                probability = 1 - self.frequency / self.frequency.max()
                probability = (probability - np.median(probability) + 1) ** (np.log(self.num_normal) * 4)
                probability = probability / probability.sum()
                if not replace and np.count_nonzero(probability) < self.positive_count:
                    probability = None
            return np.random.choice(self.num_normal, self.positive_count,
                                    replace=replace, p=probability)

        def __len__(self) -> int:
            return self.positive_count * 2

        def __getitem__(self, index: int):
            if index < self.positive_count:
                sample_index = self.num_normal + index % self.num_defects
                axes = ((), (0,), (1,), (0, 1))[index // self.num_defects]
            else:
                sample_index = int(self.normal_order[index - self.positive_count])
                self.frequency[sample_index] += 1
                axes = ()

            key = (sample_index, axes)
            if key not in self.prepared:
                self.prepared[key] = self.prepare_item(sample_index, axes)
            return self.prepared[key]

        def prepare_item(self, sample_index: int, axes: tuple[int, ...]):
            sample = self.raw.samples[sample_index]
            label = int(sample_index >= self.num_normal)
            if label:
                offset = sample_index - self.num_normal
                mask = cv2.dilate(self.raw.masks[offset], np.ones((settings["dilate"],) * 2, dtype=np.uint8))
                mask = np.flip(mask, axis=axes)
            else:
                mask = np.zeros((518, 518), dtype=np.uint8)

            weights = np.ones(mask.shape, dtype=np.float32)
            count, components = cv2.connectedComponents(mask)
            for component in range(1, count):
                component_mask = components == component
                distances = distance_transform_edt(component_mask)
                weight, power = settings["dt"]
                weights[component_mask] = weight * (distances[component_mask] / distances.max()) ** power
            image = normalize(np.flip(resize_rgb(sample, size), axis=axes).copy())
            mask = cv2.resize(mask, size[::-1], interpolation=cv2.INTER_NEAREST)
            weights = cv2.resize(weights, size[::-1], interpolation=cv2.INTER_NEAREST)
            return image, mask, weights, label

        def state_dict(self) -> dict:
            return {"frequency": self.frequency, "normal_order": self.normal_order}

        def load_state_dict(self, state: dict) -> None:
            self.frequency = state["frequency"]
            self.normal_order = state["normal_order"]

    dataset = BalancedTrainingImages()
    # Keep sampler state in this process so it can be checkpointed exactly.
    loader = DataLoader(dataset, batch_size=settings["batch"], shuffle=True)
    model = SuperSimpleNet(image_size=size, config=settings).to(device)
    model.feature_extractor.requires_grad_(False)
    optimizer, scheduler = model.get_optimizers()

    def train_epoch(epoch: int) -> float:
        if epoch:
            dataset.normal_order = dataset.sample_normal_images()
        model.train()
        loss_sum = 0.0
        feature_size = (model.fh, model.fw)
        for images, masks, weights, labels in loader:
            images = images.to(device)
            labels = labels.to(device, dtype=torch.float32)
            masks = F.interpolate(masks[:, None].float().to(device), size=feature_size, mode="bilinear", align_corners=True)
            masks = (masks >= 0.5).float()
            weights = F.interpolate(weights[:, None].to(device), size=feature_size, mode="bilinear", align_corners=True)
            weights = torch.cat((weights, weights))
            optimizer.zero_grad()
            maps, scores, masks, labels = model(images, masks, labels)
            positive = masks > 0
            margins = torch.where(positive, 0.5 - maps, maps + 0.5).clamp_min(0) * weights
            positive_loss = margins[positive].mean() if positive.any() else 0.0
            negative_loss = margins[~positive].mean() if (~positive).any() else 0.0
            segmentation = (focal_loss(maps.sigmoid(), masks, reduction="none") * weights).mean()
            loss = positive_loss + negative_loss + segmentation + focal_loss(scores.sigmoid(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            loss_sum += float(loss.detach())
        return loss_sum / len(loader)

    run.train_epochs(model, optimizer, train_epoch, not args.no_resume, scheduler=scheduler, dataset=dataset)

    @torch.no_grad()
    def predict(samples) -> np.ndarray:
        model.eval()
        maps = []
        for start in range(0, len(samples), settings["batch"]):
            chunk = samples[start:start + settings["batch"]]
            images = torch.stack([normalize(resize_rgb(sample, size)) for sample in chunk]).to(device)
            scores, _ = model(images)
            maps.append(aligned_maps(scores.sigmoid(), protocol["data"]["image_size"]))
        return np.concatenate(maps)

    params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    run.save_result(predict(fold.test_samples), predict(split.calib), params)


if __name__ == "__main__":
    main()
