#!/usr/bin/env python3
"""Run the xcyao00/PRNet community implementation on the shared MVTec AD split."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from baseline_protocol import (
    PROJECT_ROOT,
    BaselineRun,
    aligned_maps,
    baseline_parser,
    prepare_category,
    resize_rgb,
    stage_copy_paste_inputs,
)
from cc_refinenet.utils import atomic_torch_save


class PRNetActivationStorage:
    """Keep large saved activations on the host with a bounded pinned-memory allocation."""

    def __init__(self) -> None:
        self.remaining_pinned_bytes = 1536 * 1024**2

    def pack(self, tensor: torch.Tensor) -> tuple[torch.device | None, torch.Tensor]:
        detached = tensor.detach()
        nbytes = tensor.numel() * tensor.element_size()
        if not tensor.is_cuda or nbytes < 512 * 1024**2:
            return None, detached
        if nbytes > self.remaining_pinned_bytes:
            return tensor.device, detached.cpu()
        packed = torch.empty_like(detached, device="cpu", pin_memory=True)
        packed.copy_(detached)
        self.remaining_pinned_bytes -= nbytes
        return tensor.device, packed


    @staticmethod
    def unpack(saved: tuple[torch.device | None, torch.Tensor]) -> torch.Tensor:
        device, tensor = saved
        return tensor if device is None else tensor.to(device, non_blocking=tensor.is_pinned())


def main() -> None:
    parser = baseline_parser(__doc__)
    parser.add_argument("--augmentation", required=True, choices=["dtd", "mvtec-only"])
    parser.add_argument("--dtd-images", type=Path)
    args = parser.parse_args()
    dtd_path = args.dtd_images.resolve() if args.dtd_images else None
    if args.augmentation == "dtd" and (dtd_path is None or not any(dtd_path.glob("*/*.jpg"))):
        parser.error("--augmentation dtd requires the DTD images directory")
    if args.augmentation == "mvtec-only" and dtd_path is not None:
        parser.error("--dtd-images requires --augmentation dtd")

    upstream = PROJECT_ROOT / "baselines" / "PRNet"
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    sys.path.insert(0, str(upstream))
    import create_proto_feature_maps as prototype_builder
    from datasets.mvtec import TRAINMVTEC
    from losses.focal_loss import FocalLoss
    from losses.smooth_l1_loss import SmoothL1Loss
    from models.prnet import PRNet
    from utils import load_prototype_features

    protocol, split, fold = prepare_category(args.config, args.category)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    settings = {
        "upstream": "xcyao00/PRNet (community implementation)",
        "revision": revision,
        "backbone": "resnet18",
        "input_size": [256, 256],
        "epochs": 700,
        "batch_size": 48,
        "optimizer": "Adam",
        "learning_rate": 1e-4,
        "weight_decay": 1e-2,
        "focal_alpha": 0.5,
        "focal_gamma": 4,
        "weight_lambda": 5,
        "prototype_fraction": 0.10,
        "augmentation": args.augmentation,
        "dtd_images": str(dtd_path) if dtd_path else None,
        "device": str(device),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
    run = BaselineRun("baseline_prnet", protocol, split, fold, settings)
    if run.completed(not args.no_resume):
        return
    staging, bank_fit_rows, defect_rows = stage_copy_paste_inputs(run, upstream / "fg_mask.zip")
    if not hasattr(Image, "ANTIALIAS"):
        Image.ANTIALIAS = Image.Resampling.LANCZOS

    class CopyPasteDataset(TRAINMVTEC):
        def load_dataset_folder(self):
            return (*map(list, zip(*bank_fit_rows)), *map(list, zip(*defect_rows)))

    dataset = CopyPasteDataset("", str(dtd_path or staging), class_name=split.category,
                               img_size=256, crp_size=256, msk_size=256, msk_crp_size=256,
                               num_anomalies=len(defect_rows))
    if len(dataset.a_imgs) < len(defect_rows):
        dataset.a_imgs, dataset.a_labels, dataset.a_masks = map(list, zip(*defect_rows))
    if args.augmentation == "mvtec-only":
        dataset.num_pseudo_anomalies = 0
    os.chdir(staging)
    loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True, num_workers=8, drop_last=True)

    normalize = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class PrototypeDataset(Dataset):
        def __init__(self, *unused, **options):
            self.samples = split.bank_fit

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int):
            return normalize(resize_rgb(self.samples[index], (256, 256))), 0, 0, "", ""

    prototype_file = run.weights / "bank_fit_prototypes.pt"
    if args.no_resume or not prototype_file.is_file():
        prototype_builder.MVTEC = PrototypeDataset
        prototype_builder.device = device
        prototype_builder.create_proto_feature_maps(split.category, ratio=settings["prototype_fraction"])
        prototypes = load_prototype_features("prototypes", split.category, device)
        atomic_torch_save(prototype_file, {"config_sha256": run.config_sha256, "prototypes": prototypes})
    else:
        payload = torch.load(prototype_file, map_location=device, weights_only=True)
        if payload["config_sha256"] != run.config_sha256:
            raise ValueError("Prototype cache does not match the experiment configuration")
        prototypes = payload["prototypes"]

    model = PRNet(settings["backbone"], num_classes=1, device=device).to(device)
    model.encoder.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    smooth_l1 = SmoothL1Loss()
    focal = FocalLoss(alpha=settings["focal_alpha"], gamma=settings["focal_gamma"])
    run.log("RUNTIME CUDA activations of at least 512 MiB are saved on the host with a 1536 MiB pinned budget per batch")

    def train_epoch(epoch: int) -> float:
        model.train()
        loss_sum = 0.0
        for images, _, masks in loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            activation_storage = PRNetActivationStorage()
            with torch.autograd.graph.saved_tensors_hooks(activation_storage.pack, activation_storage.unpack):
                probabilities = model(images, prototypes).sigmoid()
                segmentation = smooth_l1(probabilities, masks)
                classified = focal(torch.cat([1 - probabilities, probabilities], dim=1), masks)
                loss = segmentation + settings["weight_lambda"] * classified
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
        return loss_sum / len(loader)

    run.train_epochs(model, optimizer, train_epoch, not args.no_resume)

    @torch.no_grad()
    def predict(samples) -> np.ndarray:
        model.eval()
        maps = []
        for first in range(0, len(samples), settings["batch_size"]):
            chunk = samples[first:first + settings["batch_size"]]
            images = torch.stack([normalize(resize_rgb(sample, (256, 256))) for sample in chunk]).to(device)
            maps.append(aligned_maps(model(images, prototypes).sigmoid(), protocol["data"]["image_size"]))
        return np.concatenate(maps)

    params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    run.save_result(predict(fold.test_samples), predict(split.calib), params)


if __name__ == "__main__":
    main()
