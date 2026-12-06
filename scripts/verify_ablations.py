#!/usr/bin/env python3
"""Verify the fixed MVTec AD ablation suite and write its verified macro averages."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import yaml

from run_all15 import ALL_15_CATEGORIES, PROJECT_ROOT
from cc_refinenet.config import load_config
from cc_refinenet.data import discover_category, prepare_fold
from cc_refinenet.utils import atomic_write_text


ABLATIONS = {
    "ablation_full_final": "configs/default.yaml",
    "ablation_patchcore_baseline": "configs/ablations/patchcore_baseline.yaml",
    "ablation_fixed_grid_22x22": "configs/ablations/fixed_grid_22x22.yaml",
    "ablation_no_dc_channel": "configs/ablations/no_dc_channel.yaml",
    "ablation_no_self_attention": "configs/ablations/no_self_attention.yaml",
    "ablation_no_prototypes": "configs/ablations/no_prototypes.yaml",
    "ablation_no_geometry": "configs/ablations/no_geometry.yaml",
    "ablation_no_max_pool": "configs/ablations/no_max_pool.yaml",
}

SUPERVISED_BASELINES = {
    "baseline_supersimplenet": "SuperSimpleNet",
    "baseline_bgad": "BGAD",
    "baseline_prnet": "PRNet（社区复现）",
    "baseline_segdecnet": "SegDecNet",
}

BGAD_SCORE_FORMULA = "log_likelihood_per_feature_dimension_bank_fit"

BASELINE_PROTOCOL_NOTES = {
    "baseline_supersimplenet": "SuperSimpleNet 使用 JIMS 分支的 Sensum 有监督超参，输入为 256×256，训练 300 轮。",
    "baseline_bgad": "BGAD 按作者的监督训练配置执行 25 个阶段，每阶段 8 个子轮次。按作者公式在每一层以特征维数归一化对数似然，分数基准从 `bank_fit` 拟合。",
    "baseline_prnet": "PRNet 使用 `xcyao00/PRNet` 社区复现，训练 700 轮。训练数据限于协议指定的 MVTec AD 样本，关闭依赖 DTD 的合成分支。",
    "baseline_segdecnet": "SegDecNet 使用作者的 KSDD2 全监督配置，输入为 640×232，训练 50 轮。",
}

METRICS = {
    "Rec@1%FPR": "recall_at_1pct_fpr",
    "CalibRec": "test_recall_at_calib_tau",
    "CalibFPR": "test_fpr_at_calib_tau",
    "P-AUROC": "p_auroc",
    "AUPRO": "aupro",
}


def mask_hashes(cfg: dict) -> dict[str, str]:
    data = cfg["data"]
    hashes = {}
    for category in ALL_15_CATEGORIES:
        split = discover_category(cfg["paths"]["data_root"], category, data["normal_seed"], data["bank_fraction"])
        positions = {sample.key: index for index, sample in enumerate(split.all_samples)}
        fold = prepare_fold(split, positions, fold_id=0, image_size=data["image_size"], noise_cfg=cfg["noise"])
        hashes[category] = fold.noisy_mask_sha256
    return hashes


def verify_category(name: str, config: str, category: str, output_dir: Path, mask_hash: str) -> dict:
    directory = output_dir / name / category / "fold0_seed42"
    result = json.loads((directory / "result.json").read_text())
    locked = yaml.safe_load((directory / "config_resolved.yaml").read_text())
    expected = load_config(
        PROJECT_ROOT / config,
        overrides=[
            f"experiment_name={name}",
            f"data.category={category}",
            f"paths.output_dir={output_dir}",
        ],
    )
    if locked != expected or result["config_sha256"] != expected["config_sha256"]:
        raise ValueError(f"Resolved configuration mismatch for {name}/{category}")
    if (result["experiment_name"], result["category"], result["fold_id"], result["seed"]) != (name, category, 0, 42):
        raise ValueError(f"Result identity mismatch for {name}/{category}")
    if result["noisy_mask_sha256"] != mask_hash:
        raise ValueError(f"Training mask hash mismatch for {name}/{category}")
    if result["distance_normalization_source"] != "bank_fit":
        raise ValueError(f"Unsupported distance normalization source for {name}/{category}")
    if not (directory / "train.log").is_file():
        raise FileNotFoundError(directory / "train.log")

    if expected["mode"] == "cc_refinenet":
        if result["cc_refinenet"]["epochs_completed"] != expected["train"]["epochs"]:
            raise ValueError(f"Training epochs incomplete for {name}/{category}")
        for filename in ("last.pt", "best_train_loss.pt", "checkpoint.pt"):
            if not (directory / "weights" / filename).is_file():
                raise FileNotFoundError(directory / "weights" / filename)
    elif result["cc_refinenet"]["parameters"]["trainable"] != 0:
        raise ValueError(f"Expected zero trained parameters for {name}/{category}")

    if any(not math.isfinite(result["metrics"][metric]) for metric in METRICS.values()):
        raise ValueError(f"Non-finite metric for {name}/{category}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--with-baselines", action="store_true")
    comparison.add_argument("--baselines", choices=tuple(SUPERVISED_BASELINES), nargs="+")
    args = parser.parse_args()
    selected_baselines = set(SUPERVISED_BASELINES if args.with_baselines else args.baselines or ())
    output_dir = args.output_dir.resolve()
    expected_hashes = mask_hashes(load_config())
    headers = ["实验", "类别数", "骨干", "输入", "可训练参数", *METRICS]
    rows = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for name, config in ABLATIONS.items():
        summary = json.loads((output_dir / name / "summary_15class.json").read_text())
        if summary["completed_categories"] != 15 or set(summary["per_category"]) != set(ALL_15_CATEGORIES):
            raise ValueError(f"Incomplete summary for {name}")
        results = [
            verify_category(name, config, category, output_dir, expected_hashes[category])
            for category in ALL_15_CATEGORIES
        ]
        identities = {
            (result["backbone"], result["input_size"], result["cc_refinenet"]["parameters"]["trainable"])
            for result in results
        }
        if len(identities) != 1:
            raise ValueError(f"Inconsistent backbone, input size or parameter count for {name}")
        backbone, size, params = identities.pop()
        means = [statistics.fmean(result["metrics"][metric] for result in results) for metric in METRICS.values()]
        columns = [name, "15", backbone, f"{size}×{size}", f"{params:,}", *(f"{mean:.6f}" for mean in means)]
        rows.append("| " + " | ".join(columns) + " |")

    protocol_notes = [
        "MVTec AD 15 类宏平均。`fold=0`，`seed=42`。逐类指标见各实验的 `summary_15class.json`。",
        "各方法共用训练、校准和测试划分。统一在 518×518 上评测，Rec@1%FPR 的上限为 1%，AUPRO 积分至 30% FPR，使用 512 个阈值。",
        "各实验的训练掩码 SHA-256 已与从原始数据重新生成的折内掩码逐类核对。",
    ]
    ablation_path = output_dir / "ablation_verified.md"
    atomic_write_text(ablation_path, "\n".join(["# CC-RefineNet 消融结果", "", *protocol_notes, "", *rows, ""]))
    if selected_baselines:
        # The full proposed model is the common comparison reference.
        comparison_rows = [rows[0].replace("实验", "方法", 1), rows[1],
                           rows[2].replace("ablation_full_final", "CC-RefineNet（完整模型）", 1)]
        for name, display_name in SUPERVISED_BASELINES.items():
            if name not in selected_baselines:
                continue
            summary = json.loads((output_dir / name / "summary_15class.json").read_text())
            categories = summary["per_category"]
            if summary["completed_categories"] != 15 or set(categories) != set(expected_hashes):
                raise ValueError(f"Incomplete baseline summary for {name}")
            if any(categories[category]["noisy_mask_sha256"] != digest for category, digest in expected_hashes.items()):
                raise ValueError(f"Baseline mask hash mismatch for {name}")
            for category, row in categories.items():
                category_result = output_dir / name / category / "fold0_seed42" / "result.json"
                if json.loads(category_result.read_text()) != row:
                    raise ValueError(f"Baseline summary differs from the recorded result for {name}/{category}")
                if name == "baseline_bgad" and row.get("score_formula") != BGAD_SCORE_FORMULA:
                    raise ValueError(f"BGAD scoring formula not verified for {category}")
                if any(not math.isfinite(row["metrics"][metric]) for metric in METRICS.values()):
                    raise ValueError(f"Non-finite metric for {name}/{category}")
            size = "×".join(str(dimension) for dimension in summary["input_size"])
            means = [statistics.fmean(row["metrics"][metric] for row in categories.values()) for metric in METRICS.values()]
            columns = [display_name, "15", summary["backbone"], size, f"{summary['trainable_params']:,}",
                       *(f"{mean:.6f}" for mean in means)]
            comparison_rows.append("| " + " | ".join(columns) + " |")
        report = [
            "# CC-RefineNet 对照实验结果",
            "",
            *protocol_notes,
            "",
            *comparison_rows,
            "",
            "监督对照的训练配置与数据适配如下。",
            "",
            *(f"- {note}" for name, note in BASELINE_PROTOCOL_NOTES.items() if name in selected_baselines),
            "",
        ]
        comparison_path = output_dir / "comparison_verified.md"
        atomic_write_text(comparison_path, "\n".join(report))
        count = len(ABLATIONS) + len(selected_baselines)
        print(f"Verified {count} methods × 15 categories. Tables saved to {ablation_path} and {comparison_path}")
    else:
        print(f"Verified 8 methods × 15 categories. Report saved to {ablation_path}")


if __name__ == "__main__":
    main()
