#!/usr/bin/env python3
"""Run the BGAD supervised preset on the common MVTec AD protocol."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import timm
import torch
import torch.nn.functional as F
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

from verify_ablations import BGAD_SCORE_FORMULA


def main() -> None:
    parser = baseline_parser(__doc__)
    parser.add_argument("--score-reference", required=True, choices=["bank_fit"])
    parser.add_argument("--evaluate-only", action="store_true", help="Re-evaluate completed training weights")
    args = parser.parse_args()
    if args.evaluate_only and args.no_resume:
        parser.error("--evaluate-only requires saved training weights")
    upstream = PROJECT_ROOT / "baselines" / "BGAD"
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    loss_patch = PROJECT_ROOT / "scripts" / "patches" / "bgad-return-training-loss.patch"
    applied = subprocess.run(["git", "-C", str(upstream), "apply", "--unidiff-zero", "--reverse", "--check", str(loss_patch)],
                             capture_output=True, check=False)
    if applied.returncode:
        raise RuntimeError(f"Apply the BGAD training-loss logging patch at {loss_patch} before running this adapter")
    sys.path[:0] = [str(upstream), str(PROJECT_ROOT / "baselines" / "FrEIA")]
    from config import parse_args as upstream_arguments
    from datasets.mvtec import MVTecFSCopyPasteDataset
    from engines.bgad_fas_train_engine import train_meta_epoch
    from models import load_flow_model, positionalencoding2d
    from utils.utils import get_logp, setting_lr_parameters

    protocol, split, fold = prepare_category(args.config, args.category)
    device = torch.device(args.device)
    saved_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], "--focal_weighting", "--pos_beta", "0.01", "--margin_tau", "0.1"]
        preset = upstream_arguments()
    finally:
        sys.argv = saved_argv
    preset.class_name = split.category
    preset.device = device
    preset.img_size = (preset.inp_size, preset.inp_size)
    preset.crop_size = preset.img_size
    preset.norm_mean, preset.norm_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    preset.num_anomalies = len(fold.train_samples)
    setting_lr_parameters(preset)
    settings = dict(vars(preset), device=str(device))

    run = BaselineRun("baseline_bgad", protocol, split, fold, {
        "upstream": "xcyao00/BGAD",
        "revision": revision,
        "backbone": preset.backbone_arch,
        "input_size": list(preset.img_size),
        "epochs": preset.meta_epochs,
        "sub_epochs": preset.sub_epochs,
        "score_reference": args.score_reference,
        "optimizer": "Adam",
        "upstream_config": settings,
    })
    completed = run.completed(not args.no_resume)
    if completed:
        previous = json.loads((run.directory / "result.json").read_text())
        if previous.get("score_formula") == BGAD_SCORE_FORMULA:
            return
    if args.evaluate_only and not completed:
        raise FileNotFoundError(f"Completed BGAD training required for {split.category}")

    edge = protocol["data"]["image_size"]
    normalize = T.Normalize(preset.norm_mean, preset.norm_std)

    class ImageDataset(Dataset):
        def __init__(self, samples):
            self.samples = samples

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int):
            image = normalize(T.functional.to_tensor(resize_rgb(self.samples[index], preset.img_size)))
            return image, 0, torch.zeros((1, *preset.img_size)), "", ""

    if not completed:
        # The original CopyPaste augmenter reads matched image, mask and foreground files.
        # Stage only training images and masks derived from the shared protocol.
        staging, bank_fit_rows, defect_rows = stage_copy_paste_inputs(run, upstream / "fg_mask.zip")

        # Keep the upstream augmentation and sampling while providing the approved rows.
        if not hasattr(Image, "ANTIALIAS"):
            Image.ANTIALIAS = Image.Resampling.LANCZOS

        class CopyPasteDataset(MVTecFSCopyPasteDataset):
            def __init__(self, config):
                super().__init__(config)
                self.direct_end = len(self.n_imgs) + self.anomaly_nums * self.reuse_times
                load = super().__getitem__
                self.direct_items = [load(i) for i in range(len(self.n_imgs) + self.anomaly_nums)]

            def load_dataset_folder(self):
                return (*map(list, zip(*bank_fit_rows)), *map(list, zip(*defect_rows)))

            def __getitem__(self, index):
                if index >= self.direct_end:
                    return super().__getitem__(index)
                if index >= len(self.n_imgs):
                    index = len(self.n_imgs) + (index - len(self.n_imgs)) % self.anomaly_nums
                return self.direct_items[index]

        paste_dataset = CopyPasteDataset(preset)
        os.chdir(staging)
        normal_dataset = ImageDataset(split.bank_fit)
        normal_loader = DataLoader(normal_dataset, batch_size=preset.batch_size, shuffle=True,
                                   num_workers=preset.num_workers, drop_last=True, pin_memory=True)
        paste_loader = DataLoader(paste_dataset, batch_size=preset.batch_size, shuffle=True,
                                  num_workers=preset.num_workers, drop_last=True, pin_memory=True)

    encoder = timm.create_model(preset.backbone_arch, features_only=True, pretrained=True,
                                out_indices=tuple(range(1, preset.feature_levels + 1))).to(device).eval()
    encoder.requires_grad_(False)
    decoders = torch.nn.ModuleList(load_flow_model(preset, channels) for channels in encoder.feature_info.channels()).to(device)
    if completed:
        run.log(f"RE-EVALUATE {split.category} from saved final weights")
        decoders.load_state_dict(torch.load(run.weights / "last.pt", map_location="cpu", weights_only=True))
    else:
        optimizer = torch.optim.Adam(decoders.parameters(), lr=preset.lr)

        def train_epoch(epoch: int) -> float:
            return train_meta_epoch(preset, epoch, [normal_loader, paste_loader], encoder, decoders, optimizer)

        run.train_epochs(decoders, optimizer, train_epoch, not args.no_resume)
    decoders.eval()

    @torch.no_grad()
    def log_likelihoods(samples) -> list[torch.Tensor]:
        outputs = [[] for _ in decoders]
        loader = DataLoader(ImageDataset(samples), batch_size=1, shuffle=False)
        for images, *_ in loader:
            for decoder, features, maps in zip(decoders, encoder(images.to(device)), outputs, strict=True):
                n, c, height, width = features.shape
                positions = positionalencoding2d(preset.pos_embed_dim, height, width).to(device)
                conditions = positions.permute(1, 2, 0).reshape(height * width, -1).repeat(n, 1)
                patches = features.permute(0, 2, 3, 1).reshape(-1, c)
                latent, log_det = decoder(patches, [conditions])
                logp = get_logp(c, latent, log_det) / c
                maps.append(logp.reshape(n, 1, height, width).cpu())
        return [torch.cat(maps) for maps in outputs]

    reference = log_likelihoods(split.bank_fit)
    maxima = [maps.max() for maps in reference]

    def normality(maps: list[torch.Tensor]) -> torch.Tensor:
        return sum(
            F.interpolate((level - maximum).exp(), size=preset.img_size, mode="bilinear", align_corners=True)
            for level, maximum in zip(maps, maxima, strict=True)
        )

    score_offset = normality(reference).max()
    del reference
    run.log(f"INFERENCE reference=bank_fit offsets={[float(value) for value in maxima]} score_offset={float(score_offset)}")

    def predict(samples) -> np.ndarray:
        return aligned_maps(score_offset - normality(log_likelihoods(samples)), edge)

    params = sum(parameter.numel() for parameter in decoders.parameters() if parameter.requires_grad)
    run.save_result(predict(fold.test_samples), predict(split.calib), params, score_formula=BGAD_SCORE_FORMULA)


if __name__ == "__main__":
    main()
