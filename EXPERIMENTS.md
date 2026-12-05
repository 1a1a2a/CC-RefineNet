# CC-RefineNet 实验执行手册（8 项消融 + 4 个同赛道基线）

本手册用于在 `/home/share/projects/CC-RefineNet` 下完成全部最终实验。所有实验统一覆盖 MVTec AD 全 15 类，固定单折单随机种子（`fold=0, seed=42`），严格保证数据口径完全一致、测试集零泄露、对比公平。

---

## 一、全局铁律（所有消融与基线必须严格遵守）

以下 6 条为硬性红线，违反任意一条均视为无效实验：

1. **唯一数据划分入口（禁止使用基线仓库自带划分）**
   - 所有消融与 4 个基线都必须直接调用本项目 `src/cc_refinenet/data.py` 中的 `discover_category` 和 `prepare_fold`：
     - `normal_seed=42`，`bank_fraction=0.75`，`fold_id=0`，`image_size=518`；
     - `noise` 参数固定：`selected_image_fraction=0.30`，`erased_area_fraction=0.30`，`seed_base=42`。
   - 数据角色严格隔离：
     - `split.bank_fit`（75% 正常训练图）：**唯一允许**参与训练或建库的正常样本；
     - `split.calib`（25% 正常校准图）：**严禁参与训练、建库或早停选模**，仅在训练彻底结束后用于估计部署阈值 `calib_tau_1pct`；
     - `fold.train_samples` + `fold.noisy_masks`（含 30% 漏标的已知缺陷图）：所有有监督/半监督方法**必须喂完全同一份 `fold.noisy_masks`**（核验 `fold.noisy_mask_sha256` 一致，严禁给任何方法喂 `clean_masks` 或另写随机擦除）；
     - `fold.test_samples` + `fold.test_masks`（`test_good + defect_folds[0]`，未见缺陷类型留出）：**唯一测试集，全程只读**，严禁用于早停、挑 best epoch、调超参或定阈值。
2. **统一全图分辨率与掩码对齐（严禁 CenterCrop）**
   - 评测掩码统一为全图 `518x518`（`fold.test_masks`），严禁对测试图或掩码做 `CenterCrop` 裁边。
   - 若某个基线网络要求固定输入尺寸（如 `256x256` 或 `512x512`），请做整图 Resize 输入网络，推理得到的像素异常图再用双线性插值 `F.interpolate(..., size=(518, 518), mode="bilinear", align_corners=False)` 对齐到 `518x518` 后再评测。
3. **唯一评测算子（严禁混用各基线自带指标函数）**
   - 所有消融与 4 个基线推理产出 `(N_test, 518, 518)` 的 `float32` 测试异常图与 `(N_calib, 518, 518)` 的 `float32` 校准异常图后，**必须统一调用本项目 `src/cc_refinenet/metrics.py` 中的 `evaluate_predictions`**，参数固定：`fpr_limit=0.01`，`aupro_fpr_limit=0.30`，`aupro_thresholds=512`。
   - 统一如实记录全部 5 项指标（全 15 类宏平均 + 逐类明细）：`Rec@1%FPR`、`CalibRec`、`CalibFPR`、`P-AUROC`、`AUPRO`，以及可训练参数量。
4. **权重选择与超参公平性**
   - 全 15 类使用各自统一超参数，严禁按测试集表现逐类调参或用测试集挑选最优 epoch（统一评测末轮权重 `last` 或按训练损失保存的权重）。
   - 4 个基线必须按各自官方默认网络结构、优化器与训练轮数完整训满，严禁削减基线训练轮数或随意改动官方默认超参；最终汇总表中必须明确标注每个方法的骨干网络、输入分辨率和可训练参数量。
5. **环境与 GPU 规范**
   - 默认复用服务器已有 Conda 环境：`/home/share/miniconda3/envs/ascl`（Python 3.12.15、PyTorch 2.6.0+cu124）。不要覆盖或大规模升级该环境；若某个基线有冲突依赖，请为其新建独立 Conda 环境。
   - 优先使用 3 张 RTX 30 系显卡（`CUDA_DEVICE_ORDER=PCI_BUS_ID`，PCI ID 为 `1 3 4`）。
   - 克隆 GitHub 或下载预训练权重时，仅使用命令级临时代理，禁止写入全局配置：
     `HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 <command>`
6. **产物留存与断点**
   - 每项实验保存锁定配置 `config_resolved.yaml`、训练日志 `train.log`、末轮权重与逐类 `result.json`，方便随时核查与复现。

---

## 二、运行前检查（约 10 秒）

进入项目目录，先跑单元测试与配置干跑检查：

```bash
cd /home/share/projects/CC-RefineNet
/home/share/miniconda3/envs/ascl/bin/python -m unittest discover -s tests -v
/home/share/miniconda3/envs/ascl/bin/python scripts/run.py --config configs/default.yaml --dry-run
```

复用已有 DINOv2 全 15 类特征缓存（避免重复耗时提取约 51 GB 缓存）：
- 缓存目录位于 `/home/share/projects/CC_RefineNet_old/cache`；
- 下方全部消融命令均通过 `--set paths.cache_dir=/home/share/projects/CC_RefineNet_old/cache` 直接只读复用该缓存（若换机器运行，删掉该 `--set` 参数即会自动在本地 `cache/` 生成）。

---

## 三、Part A：8 项核心消融实验（直接开跑）

全部 8 份配置文件已内置在 `configs/` 中，严格单变量控制（每次只改一个开关，全 15 类，`fold=0, seed=42`）。3 张 RTX 30 系显卡上全部 8 项总耗时约 `55–60 分钟`。

| 编号 | 实验名称 | 配置文件 | 改动点（相对最终版） |
|---:|---|---|---|
| 1 | `ablation_full_final` | `configs/default.yaml` | 完整最终版（`SLICO-512`，`562,035` 参数） |
| 2 | `ablation_patchcore_baseline` | `configs/ablations/patchcore_baseline.yaml` | 纯无监督正常记忆库底座（`0` 可训练参数） |
| 3 | `ablation_fixed_grid_22x22` | `configs/ablations/fixed_grid_22x22.yaml` | 替换 `SLICO-512` 物理轮廓为固定规则网格 `22x22` |
| 4 | `ablation_no_dc_channel` | `configs/ablations/no_dc_channel.yaml` | 去掉无监督距离先验通道 `Dc`（`3072` 维纯语义输入） |
| 5 | `ablation_no_self_attention` | `configs/ablations/no_self_attention.yaml` | 去掉同图轮廓自注意力 |
| 6 | `ablation_no_prototypes` | `configs/ablations/no_prototypes.yaml` | 去掉内部 32 个可学习原型交叉注意力 |
| 7 | `ablation_no_geometry` | `configs/ablations/no_geometry.yaml` | 去掉 5 维轮廓位置/形状编码 |
| 8 | `ablation_no_max_pool` | `configs/ablations/no_max_pool.yaml` | 去掉轮廓最大池化（仅保留轮廓均值池化） |

一键顺序执行全部 8 项消融并汇总表格：

```bash
cd /home/share/projects/CC-RefineNet
PY=/home/share/miniconda3/envs/ascl/bin/python
CACHE=/home/share/projects/CC_RefineNet_old/cache

$PY scripts/run_all15.py --config configs/default.yaml --name ablation_full_final --set paths.cache_dir=$CACHE --no-resume --gpus 1 3 4 && \
$PY scripts/run_all15.py --config configs/ablations/patchcore_baseline.yaml --set paths.cache_dir=$CACHE --no-resume --gpus 1 3 4 && \
$PY scripts/run_all15.py --config configs/ablations/fixed_grid_22x22.yaml --set paths.cache_dir=$CACHE --no-resume --gpus 1 3 4 && \
$PY scripts/run_all15.py --config configs/ablations/no_dc_channel.yaml --set paths.cache_dir=$CACHE --no-resume --gpus 1 3 4 && \
$PY scripts/run_all15.py --config configs/ablations/no_self_attention.yaml --set paths.cache_dir=$CACHE --no-resume --gpus 1 3 4 && \
$PY scripts/run_all15.py --config configs/ablations/no_prototypes.yaml --set paths.cache_dir=$CACHE --no-resume --gpus 1 3 4 && \
$PY scripts/run_all15.py --config configs/ablations/no_geometry.yaml --set paths.cache_dir=$CACHE --no-resume --gpus 1 3 4 && \
$PY scripts/run_all15.py --config configs/ablations/no_max_pool.yaml --set paths.cache_dir=$CACHE --no-resume --gpus 1 3 4 && \
$PY scripts/summarize.py --output-dir outputs --save outputs/ablation_summary.md
```

说明：`configs/ablations/no_base_prior.yaml`（去掉正常参考底图 `D_base` 的纯端到端对照）也已预置，如论文需要解释为何保留正常底图，可直接按同样格式追加运行。

---

## 四、Part B：4 个同赛道基线对照实验

所有 4 个基线均属于**有监督/半监督像素级工业异常分割**赛道（均同时接收正常图与缺陷像素掩码训练，输出像素级异常热力图），与我们的任务设定严格同赛道对齐。

### 1. 4 个同赛道基线清单（仓库地址均已核验可用）

| 编号 | 基线方法 | 来源 | 开源仓库与分支 | 同赛道输入输出特点 | 3 卡全 15 类预计耗时 |
|---:|---|---|---|---|---:|
| B1 | **SuperSimpleNet** | ICPR 2024 / JIM 2025 | `https://github.com/blaz-r/SuperSimpleNet`（`jims`） | 支持有监督模式，直接输入正常图 + 缺陷掩码，输出像素级异常图 | 约 15–20 分钟 |
| B2 | **BGAD** | CVPR 2023 | `https://github.com/xcyao00/BGAD`（`main`） | 边界引导半推拉对比学习，正常图 + 缺陷掩码训练，输出像素级异常图 | 约 25–35 分钟 |
| B3 | **PRN（PRNet）** | CVPR 2023（社区复现） | `https://github.com/xcyao00/PRNet`（`main`） | 多尺度原型残差网络，正常图 + 缺陷掩码训练，输出像素级异常图（注：汇报中注明为 `xcyao00/PRNet` 复现版） | 约 25–35 分钟 |
| B4 | **SegDecNet** | Computers in Industry 2021 | `https://github.com/vicoslab/mixed-segdec-net-comind2021`（`master`） | 经典工业混合/有监督表面缺陷像素分割网络，输入正常图 + 缺陷掩码输出像素分割图 | 约 15–25 分钟 |

补充参考（无需重跑）：纯无监督参考线 `Dinomaly (CVPR 2025)` 已在 `/home/share/projects/CC_RefineNet_old/outputs/baseline_dinomaly_uni/summary_15class.json` 跑完同口径全 15 类（`Rec@1%FPR=0.7965, P-AUROC=0.9880, AUPRO=0.9662, CalibFPR=0.0678`），可直接作为“0 缺陷标注参考线”单列引用，但不要与上述 4 个有监督同赛道基线混在同一监督组内。

### 2. 克隆 4 个基线仓库（放至 `baselines/` 目录，不提交到 Git）

先在 `.gitignore` 中确认忽略 `baselines/`（或单独放项目外），再通过临时代理拉取：

```bash
mkdir -p /home/share/projects/CC-RefineNet/baselines
cd /home/share/projects/CC-RefineNet/baselines

HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 git clone --depth 1 https://github.com/blaz-r/SuperSimpleNet.git
HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 git clone --depth 1 https://github.com/xcyao00/BGAD.git
HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 git clone --depth 1 https://github.com/xcyao00/PRNet.git
HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 git clone --depth 1 https://github.com/vicoslab/mixed-segdec-net-comind2021.git SegDecNet
```

### 3. 4 个基线的统一接入接口规范（防数据不一致与泄露）

为每个基线编写独立评测入口（如 `scripts/run_baseline_<name>.py`），严格按下面标准模板取数与评测，绝不改动数据生成逻辑：

```python
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from cc_refinenet.config import load_config
from cc_refinenet.data import discover_category, prepare_fold
from cc_refinenet.metrics import evaluate_predictions
from cc_refinenet.utils import atomic_json, set_deterministic

cfg = load_config("configs/default.yaml")
set_deterministic(42, strict=False)
eval_size = int(cfg["data"]["image_size"])  # 518

split = discover_category(
    cfg["paths"]["data_root"],
    category,
    normal_seed=int(cfg["data"]["normal_seed"]),   # 42
    bank_fraction=float(cfg["data"]["bank_fraction"]),  # 0.75
)
sample_index = {s.key: i for i, s in enumerate(split.all_samples)}
fold = prepare_fold(split, sample_index, fold_id=0, image_size=eval_size, noise_cfg=cfg["noise"])

# 1) 训练数据（唯一允许使用）：
#    正常图：split.bank_fit（掩码全 0）
#    缺陷图：fold.train_samples + fold.noisy_masks（30% 漏标；核验 fold.noisy_mask_sha256）
#    若基线输入尺寸为 H_in x W_in：图像做整图双线性 Resize，noisy_masks 做整图最近邻 Resize，严禁 CenterCrop。

# 2) 推理输出（训练结束后的末轮权重）：
#    calib_maps: 对 split.calib 每张图预测并双线性插值至 (518, 518) -> shape (N_calib, 518, 518) float32
#    test_maps : 对 fold.test_samples 每张图预测并双线性插值至 (518, 518) -> shape (N_test, 518, 518) float32

# 3) 统一评测（与 CC-RefineNet 完全同一份算子与测试掩码）：
metrics = evaluate_predictions(
    test_maps,
    fold.test_masks,
    calib_normal_scores=calib_maps,
    fpr_limit=float(cfg["metrics"]["fpr"]),                    # 0.01
    aupro_fpr_limit=float(cfg["metrics"]["aupro_fpr_limit"]),  # 0.30
    aupro_thresholds=int(cfg["metrics"]["aupro_thresholds"]),  # 512
)
```

### 4. 每个基线落盘结果格式与交付自检表

每个基线的每个类别结果写入 `outputs/baseline_<name>/<category>/fold0_seed42/result.json`，至少包含 `experiment_name`、`category`、`noisy_mask_sha256`、`trainable_params`、`backbone`、`input_size`、`metrics`，并汇总生成 `outputs/baseline_<name>/summary_15class.json`（15 类宏平均 + 逐类字典）。

提交结果前逐条核对以下 6 项，全部打勾方可写入最终表格与 PPT：

- [ ] 8 项消融与 4 个基线均完整覆盖全部 15 个 MVTec 类别（`completed_categories == 15`）。
- [ ] 所有方法在每个类别上的 `noisy_mask_sha256` 与 `ablation_full_final` 完全一致（证明训练缺陷掩码一像素不差）。
- [ ] `split.calib` 与 `fold.test_samples` 均未进入任何基线的训练 DataLoader、早停判断或模型挑选逻辑。
- [ ] 所有测试异常图与校准异常图均未做 `CenterCrop`，均在 `518x518` 上调用本项目 `evaluate_predictions` 计算指标。
- [ ] 每个基线均采用各自官方默认完整训练轮数与超参，未人为砍轮数或破坏原实现。
- [ ] 最终总表同时报告全部正向与负向指标（`Rec@1%FPR`、`CalibRec`、`CalibFPR`、`P-AUROC`、`AUPRO`、骨干与可训练参数量），不挑指标展示。
