#!/usr/bin/env python3
"""Run the authors' fully supervised KSDD2 preset on the shared MVTec AD split."""

from __future__ import annotations

import subprocess
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from baseline_protocol import (
    PROJECT_ROOT,
    BaselineRun,
    aligned_maps,
    baseline_parser,
    prepare_category,
    resize_rgb,
)


def main() -> None:
    parser = baseline_parser(__doc__)
    parser.add_argument("--preset", required=True, choices=["ksdd2-fully-supervised"])
    args = parser.parse_args()
    upstream = PROJECT_ROOT / "baselines" / "SegDecNet"
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    sys.path.insert(0, str(upstream))
    from config import Config
    from data.dataset import Dataset as SegDecDataset
    from end2end import End2End

    protocol, split, fold = prepare_category(args.config, args.category)
    device = torch.device(args.device)
    preset = Config()
    preset.DATASET = "KSDD2"
    preset.NUM_SEGMENTED = len(fold.train_samples)
    preset.EPOCHS = 50
    preset.LEARNING_RATE = 0.01
    preset.DELTA_CLS_LOSS = 1
    preset.BATCH_SIZE = 1
    preset.WEIGHTED_SEG_LOSS = True
    preset.WEIGHTED_SEG_LOSS_P = 2
    preset.WEIGHTED_SEG_LOSS_MAX = 3
    preset.DYN_BALANCED_LOSS = True
    preset.GRADIENT_ADJUSTMENT = True
    preset.DILATE = 15
    preset.VALIDATE = False
    preset.VALIDATE_ON_TEST = False
    preset.SAVE_IMAGES = False
    preset.init_extra()
    size = (preset.INPUT_HEIGHT, preset.INPUT_WIDTH)

    run = BaselineRun("baseline_segdecnet", protocol, split, fold, {
        "upstream": "vicoslab/mixed-segdec-net-comind2021",
        "revision": revision,
        "preset": args.preset,
        "backbone": "SegDecNet CNN",
        "input_size": list(size),
        "epochs": preset.EPOCHS,
        "optimizer": "SGD",
        "device": str(device),
        "upstream_config": preset.get_as_dict(),
    })

    class TrainingDataset(SegDecDataset):
        def __init__(self) -> None:
            super().__init__("", preset, "TRAIN")
            self.pos_samples = []
            self.neg_samples = []
            for index, sample_data in enumerate((*split.bank_fit, *fold.train_samples)):
                image = resize_rgb(sample_data, size)[:, :, ::-1].copy()
                label = sample_data.anomalous
                if label:
                    mask = fold.noisy_masks[index - len(split.bank_fit)]
                    mask = cv2.dilate(mask, np.ones((preset.DILATE, preset.DILATE), dtype=np.uint8))
                else:
                    mask = np.zeros((518, 518), dtype=np.uint8)
                mask = cv2.resize(mask, (size[1], size[0]), interpolation=cv2.INTER_NEAREST).astype(np.float32)
                weights = self.distance_transform(mask, preset.WEIGHTED_SEG_LOSS_MAX, preset.WEIGHTED_SEG_LOSS_P)
                sample = (self.to_tensor(image), self.to_tensor(self.downsize(mask)),
                          self.to_tensor(self.downsize(weights)), True, None, None, sample_data.key)
                (self.pos_samples if label else self.neg_samples).append(sample)
            self.num_pos = len(self.pos_samples)
            self.num_neg = len(self.neg_samples)
            self.len = 2 * self.num_pos
            self.init_extra()

        def state_dict(self) -> dict:
            return {name: getattr(self, name) for name in ("counter", "neg_imgs_permutation", "neg_retrieval_freq")}

        def load_state_dict(self, state: dict) -> None:
            self.counter = state["counter"]
            self.neg_imgs_permutation = state["neg_imgs_permutation"]
            self.neg_retrieval_freq = state["neg_retrieval_freq"]

    class Trainer(End2End):
        def _get_device(self):
            return device

        def _log(self, message, lvl=5):
            run.log(message)

    dataset = TrainingDataset()
    loader = DataLoader(dataset, batch_size=preset.BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    trainer = Trainer(preset)
    model = trainer._get_model().to(device)
    optimizer = trainer._get_optimizer(model)
    loss_seg = trainer._get_loss(True)
    loss_cls = trainer._get_loss(False)
    model.set_gradient_multipliers(trainer.get_dec_gradient_multiplier())

    def train_epoch(epoch: int) -> float:
        model.train()
        seg_weight, cls_weight = trainer.get_loss_weights(epoch)
        loss_sum = 0.0
        for index, batch in enumerate(loader):
            _, _, loss, _ = trainer.training_iteration(
                batch, device, model, loss_seg, loss_cls, optimizer, seg_weight, cls_weight, None, index
            )
            loss_sum += loss
        return loss_sum / (len(loader) * preset.BATCH_SIZE)

    run.train_epochs(model, optimizer, train_epoch, not args.no_resume, dataset=dataset)

    @torch.no_grad()
    def predict(samples: tuple) -> np.ndarray:
        model.eval()
        maps = []
        for sample in samples:
            bgr = resize_rgb(sample, size)[:, :, ::-1].copy()
            image = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            _, logits = model(image)
            maps.append(aligned_maps(logits.sigmoid(), protocol["data"]["image_size"]))
        return np.concatenate(maps)

    params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    run.save_result(predict(fold.test_samples), predict(split.calib), params)


if __name__ == "__main__":
    main()
