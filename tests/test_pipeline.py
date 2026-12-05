"""Unit and end-to-end CPU smoke tests for finalized single-stage CC-RefineNet."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cc_refinenet.backbone import CategoryCache, cache_fingerprint, get_or_build_cache, nearest_squared_distance
from cc_refinenet.config import DEFAULT_CONFIG_PATH, load_config
from cc_refinenet.contours import extract_contour_partition
from cc_refinenet.data import CategorySplit, FoldData, Sample, discover_category, generate_missing_masks
from cc_refinenet.engine import run_unit
from cc_refinenet.metrics import evaluate_predictions, recall_at_fpr
from cc_refinenet.model import CCRefineNet, count_parameters


class TestConfigModelAndMetrics(unittest.TestCase):
    def test_all_configs_load_and_default_param_count_exact(self) -> None:
        ablation_dir = PROJECT_ROOT / "configs" / "ablations"
        presets = [DEFAULT_CONFIG_PATH, *sorted(ablation_dir.glob("*.yaml"))]
        self.assertGreaterEqual(len(presets), 9)
        for path in presets:
            cfg = load_config(path)
            self.assertIn("config_sha256", cfg)

        default_cfg = load_config(DEFAULT_CONFIG_PATH)
        model = CCRefineNet.from_config(default_cfg)
        self.assertEqual(count_parameters(model)["trainable"], 562_035)

    def test_invalid_config_overrides_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_config(DEFAULT_CONFIG_PATH, overrides=["contour.method=invalid_method"])
        with self.assertRaises(ValueError):
            load_config(DEFAULT_CONFIG_PATH, overrides=["train.pu_mode=unknown_pu"])
        with self.assertRaises(KeyError):
            load_config(DEFAULT_CONFIG_PATH, overrides=["model.nonexistent_flag=true"])

    def test_constant_score_map_has_zero_recall(self) -> None:
        scores = np.ones((2, 32, 32), dtype=np.float32)
        labels = np.zeros((2, 32, 32), dtype=np.uint8)
        labels[0, 10:15, 10:15] = 1
        res = recall_at_fpr(scores, labels, fpr_limit=0.01)
        self.assertEqual(res["recall_at_1pct_fpr"], 0.0)
        self.assertEqual(res["actual_fpr"], 0.0)

    def test_perfect_separation_scores_one(self) -> None:
        rng = np.random.RandomState(0)
        labels = np.zeros((3, 32, 32), dtype=np.uint8)
        labels[1, 8:16, 8:16] = 1
        labels[2, 20:26, 4:10] = 1
        scores = rng.uniform(0.0, 0.2, size=labels.shape).astype(np.float32)
        scores[labels == 1] = 10.0
        calib_scores = rng.uniform(0.0, 0.2, size=(2, 32, 32)).astype(np.float32)
        res = evaluate_predictions(scores, labels, calib_normal_scores=calib_scores)
        self.assertAlmostEqual(res["recall_at_1pct_fpr"], 1.0, places=6)
        self.assertLessEqual(res["actual_fpr"], 0.01)
        self.assertAlmostEqual(res["p_auroc"], 1.0, places=6)
        self.assertAlmostEqual(res["aupro"], 1.0, places=5)
        self.assertAlmostEqual(res["test_recall_at_calib_tau"], 1.0, places=6)

    def test_same_source_exclusion_in_memory_bank(self) -> None:
        feat = torch.zeros((4, 2, 2), dtype=torch.float16)
        feat[0, :, :] = 1.0
        bank = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        d_no_excl = nearest_squared_distance(feat, bank, torch.device("cpu"), exclude_mask=None)
        d_excl = nearest_squared_distance(
            feat, bank, torch.device("cpu"), exclude_mask=torch.tensor([True, False])
        )
        self.assertAlmostEqual(float(d_no_excl.max()), 0.0, places=5)
        self.assertAlmostEqual(float(d_excl.min()), 2.0, places=4)

    def test_all_ablation_switches_forward_backward(self) -> None:
        rgb = np.full((56, 56, 3), 180, dtype=np.uint8)
        rgb[10:26, 10:26] = np.array([30, 30, 30], dtype=np.uint8)
        part = extract_contour_partition(rgb, (56, 56), {"method": "grid", "pool_grid_size": 16, "grid_divisions": 4})

        variants = [
            {},
            {"use_self_attention": False},
            {"use_learnable_prototypes": False},
            {"use_geometry": False},
            {"use_max_pool": False},
            {"use_base_residual": False},
            {"use_self_attention": False, "use_learnable_prototypes": False, "use_geometry": False, "use_max_pool": False},
        ]
        for kwargs in variants:
            net = CCRefineNet(input_channels=17, dim=16, heads=2, ffn_dim=32, layers=1, num_prototypes=8, **kwargs)
            feat = torch.randn(1, 17, 8, 8)
            base_d = torch.rand(56, 56)
            reg_logits = net.forward_regions(feat, part)
            self.assertEqual(tuple(reg_logits.shape), (part.n_regions,))
            pmap = net.compose_pixel_map(reg_logits, base_d, part)
            self.assertEqual(tuple(pmap.shape), (56, 56))
            loss = pmap.square().mean()
            loss.backward()
            for p in net.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())


class TestEndToEndSyntheticAndCLI(unittest.TestCase):
    def _synthetic_cache_and_fold(self) -> tuple[CategoryCache, FoldData]:
        size, grid, dim = 56, 8, 16
        rng = np.random.RandomState(123)

        def mk_sample(key: str, anomalous: bool) -> Sample:
            return Sample(key, Path("/tmp/dummy.png"), None, "defect" if anomalous else "good", anomalous)

        bank_fit = tuple(mk_sample(f"cat/train/good/{i:03d}.png", False) for i in range(4))
        calib = tuple(mk_sample(f"cat/train/good/{i + 4:03d}.png", False) for i in range(2))
        test_good = tuple(mk_sample(f"cat/test/good/{i:03d}.png", False) for i in range(2))
        f0 = tuple(mk_sample(f"cat/test/d0/{i:03d}.png", True) for i in range(2))
        f1 = tuple(mk_sample(f"cat/test/d1/{i:03d}.png", True) for i in range(2))
        f2 = tuple(mk_sample(f"cat/test/d2/{i:03d}.png", True) for i in range(2))
        split = CategorySplit("synth", bank_fit, calib, test_good, (f0, f1, f2))
        all_samples = split.all_samples

        features, d_patch, d_smooth = [], [], []
        for s in all_samples:
            feat = torch.from_numpy(rng.randn(dim, grid, grid).astype(np.float16))
            dp = torch.from_numpy(rng.uniform(0.05, 0.15, size=(grid, grid)).astype(np.float32))
            ds = torch.from_numpy(rng.uniform(0.05, 0.15, size=(size, size)).astype(np.float32))
            if s.anomalous:
                ds[10:26, 10:26] = 0.95
                ds[32:44, 32:44] = 0.92
            features.append(feat)
            d_patch.append(dp)
            d_smooth.append(ds)

        cache = CategoryCache(
            split=split,
            samples=all_samples,
            sample_index={s.key: i for i, s in enumerate(all_samples)},
            features=features,
            d_patch=d_patch,
            d_smooth=d_smooth,
            memory_bank=torch.randn(10, dim),
            bank_source_indices=torch.zeros(10, dtype=torch.long),
            calibration={"v_low": 0.0, "v_high": 1.0, "patch_low": 0.0, "patch_high": 1.0},
            metadata={},
        )

        train_samples = split.supervised_train(0)
        test_samples = split.test(0)
        clean_masks = np.zeros((len(train_samples), size, size), dtype=np.uint8)
        for i in range(len(train_samples)):
            clean_masks[i, 10:26, 10:26] = 1
            clean_masks[i, 32:44, 32:44] = 1
        noisy_masks, noise_meta = generate_missing_masks(clean_masks, fold_id=0)
        test_masks = np.zeros((len(test_samples), size, size), dtype=np.uint8)
        for i, s in enumerate(test_samples):
            if s.anomalous:
                test_masks[i, 10:26, 10:26] = 1
        fold = FoldData(
            fold_id=0,
            train_samples=train_samples,
            train_indices=cache.indices(train_samples),
            test_samples=test_samples,
            test_indices=cache.indices(test_samples),
            clean_masks=clean_masks,
            noisy_masks=noisy_masks,
            test_masks=test_masks,
            clean_mask_sha256="clean",
            noisy_mask_sha256="noisy",
            noise_metadata=noise_meta,
        )
        return cache, fold

    def test_legacy_cache_normalization_uses_only_bank_fit(self) -> None:
        cache, _ = self._synthetic_cache_and_fold()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(overrides=[f"paths.cache_dir={tmp}", "data.category=synth"])
            path = Path(tmp) / f"synth_{cache_fingerprint(cfg)}.pt"
            payload = {
                "sample_keys": [sample.key for sample in cache.samples],
                "features": cache.features,
                "d_patch": cache.d_patch,
                "d_smooth": cache.d_smooth,
                "memory_bank": cache.memory_bank,
                "bank_source_indices": cache.bank_source_indices,
                "calibration": cache.calibration,
                "metadata": {},
            }
            torch.save(payload, path)
            loaded = get_or_build_cache(cfg, cache.split, torch.device("cpu"), lambda message: None)
            bank_indices = cache.indices(cache.split.bank_fit)
            expected = np.quantile(torch.stack([cache.d_patch[i] for i in bank_indices]).numpy(), 0.99)
            self.assertAlmostEqual(loaded.calibration["patch_high"], expected)
            self.assertEqual(loaded.metadata["distance_normalization_source"], "bank_fit")
            calib_index = cache.indices(cache.split.calib)[0]
            cache.d_patch[calib_index].fill_(1000.0)
            cache.d_smooth[calib_index].fill_(1000.0)
            torch.save(payload, path)
            reloaded = get_or_build_cache(cfg, cache.split, torch.device("cpu"), lambda message: None)
            self.assertEqual(loaded.calibration, reloaded.calibration)

    def test_contours_and_end_to_end_training_resume_and_summarize(self) -> None:
        cache, fold = self._synthetic_cache_and_fold()
        rgb = np.full((56, 56, 3), 180, dtype=np.uint8)
        rgb[10:26, 10:26] = np.array([30, 30, 30], dtype=np.uint8)
        for method in ("slic_zero", "slic", "felzenszwalb", "watershed", "grid"):
            part = extract_contour_partition(
                rgb,
                (56, 56),
                {
                    "method": method,
                    "pool_grid_size": 16,
                    "n_segments": 32,
                    "compactness": 10.0,
                    "sigma": 1.0,
                    "fz_scale": 50.0,
                    "fz_sigma": 0.8,
                    "fz_min_size": 16,
                    "ws_compactness": 0.001,
                    "grid_divisions": 4,
                    "max_regions": 64,
                },
            )
            self.assertGreater(part.n_regions, 1)
            self.assertEqual(part.label_full.shape, (56, 56))
            self.assertEqual(part.label_grid.shape, (16, 16))
            self.assertEqual(part.geometry.shape, (part.n_regions, 5))

        partitions = [
            extract_contour_partition(rgb, (56, 56), {"method": "grid", "pool_grid_size": 16, "grid_divisions": 4})
            for _ in range(len(cache.samples))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(
                DEFAULT_CONFIG_PATH,
                overrides=[
                    f"paths.output_dir={tmp}",
                    "experiment_name=smoke_final",
                    "data.category=synth",
                    "data.image_size=56",
                    "backbone.grid_size=8",
                    "backbone.output_dim=16",
                    "model.token_dim=16",
                    "model.ffn_dim=32",
                    "model.transformer_layers=1",
                    "model.num_prototypes=8",
                    "train.epochs=2",
                    "runtime.device=cpu",
                    "runtime.checkpoint_interval=1",
                ],
            )
            res = run_unit(
                cfg,
                cache,
                fold,
                seed=0,
                device=torch.device("cpu"),
                partitions=partitions,
                partition_summary={"method": "grid", "mean_regions": 16.0},
                resume=False,
            )
            run_dir = Path(tmp) / "smoke_final" / "synth" / "fold0_seed0"
            self.assertTrue((run_dir / "config_resolved.yaml").is_file())
            self.assertTrue((run_dir / "result.json").is_file())
            self.assertTrue((run_dir / "weights" / "checkpoint.pt").is_file())
            self.assertTrue((run_dir / "weights" / "last.pt").is_file())
            self.assertTrue(np.isfinite(res["metrics"]["aupro"]))

            res_resume = run_unit(
                cfg,
                cache,
                fold,
                seed=0,
                device=torch.device("cpu"),
                partitions=partitions,
                partition_summary={"method": "grid", "mean_regions": 16.0},
                resume=True,
            )
            self.assertEqual(res_resume["cc_refinenet"]["epochs_completed"], 2)

            cfg_base = load_config(
                PROJECT_ROOT / "configs" / "ablations" / "patchcore_baseline.yaml",
                overrides=[f"paths.output_dir={tmp}", "data.category=synth", "data.image_size=56"],
            )
            run_unit(cfg_base, cache, fold, seed=0, device=torch.device("cpu"))

            proc = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "scripts" / "summarize.py"), "--output-dir", tmp],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("smoke_final", proc.stdout)
            self.assertIn("ablation_patchcore_baseline", proc.stdout)

    def test_real_mvtec_discovery_and_cli_dry_run(self) -> None:
        cfg = load_config(DEFAULT_CONFIG_PATH)
        data_root = Path(cfg["paths"]["data_root"])
        if data_root.is_dir():
            for cat in ("bottle", "cable", "capsule", "hazelnut", "toothbrush"):
                split = discover_category(data_root, cat)
                self.assertGreater(len(split.bank_fit), 0)
                self.assertGreater(len(split.calib), 0)
                self.assertGreater(len(split.test_good), 0)
        proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run.py"),
                "--config",
                str(DEFAULT_CONFIG_PATH),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Planned units (1)", proc.stdout)


if __name__ == "__main__":
    unittest.main()
