# CC-RefineNet 实验复现指南（8 项消融 + 4 个同赛道基线）

本指南用于在任意 Linux / GPU 环境下完整复现 CC-RefineNet 的全部消融实验与同赛道监督/半监督基线对比。所有实验统一覆盖 MVTec AD 全 15 类，默认单折单随机种子（`fold=0, seed=42`），严格保证数据划分一致、测试集零泄露与评测口径公平。

---

## 一、实验协议与公平性要求

所有消融实验与基线对照均需严格遵守以下 6 条协议：

1. **统一数据划分与漏标掩码（禁止使用基线仓库自带划分）**
   - 必须直接调用本项目 `src/cc_refinenet/data.py` 中的 `discover_category` 和 `prepare_fold`：
     - 划分参数：`normal_seed=42`、`bank_fraction=0.75`、`fold_id=0`、`image_size=518`；
     - 漏标噪声参数：`selected_image_fraction=0.30`、`erased_area_fraction=0.30`、`seed_base=42`。
   - 数据角色隔离：
     - `split.bank_fit`（75% 正常训练图）：唯一允许参与训练或构建记忆库的正常样本；
     - `split.calib`（25% 正常校准图）：不参与训练、建库或早停选模，仅在训练彻底结束后用于估计部署阈值 `calib_tau_1pct`；
     - `fold.train_samples` + `fold.noisy_masks`（含 30% 漏标的已知缺陷图）：所有有监督/半监督方法必须使用完全同一份 `fold.noisy_masks`（核验 `fold.noisy_mask_sha256` 一致，禁止使用 `clean_masks` 或另写随机擦除逻辑）；
     - `fold.test_samples` + `fold.test_masks`（`test_good + defect_folds[0]`，留出未见缺陷类型）：全程只读，禁止用于早停、挑选最优 epoch、调参或定阈值。
2. **统一全图分辨率与掩码对齐（禁止 CenterCrop）**
   - 评测掩码统一为全图 `518x518`（`fold.test_masks`），禁止对测试图或掩码做 `CenterCrop` 裁边。
   - 若某个基线要求固定输入分辨率（如 `256x256` 或 `512x512`），需整图 Resize 输入网络，推理得到的像素异常图使用双线性插值 `F.interpolate(..., size=(518, 518), mode="bilinear", align_corners=False)` 对齐到 `518x518` 后再评测。
3. **统一评测算子（禁止混用各基线自带指标脚本）**
   - 各方法推理产出 `(N_test, 518, 518)` 的 `float32` 测试异常图与 `(N_calib, 518, 518)` 的 `float32` 校准异常图后，统一调用本项目 `src/cc_refinenet/metrics.py` 中的 `evaluate_predictions`，参数固定为 `fpr_limit=0.01`、`aupro_fpr_limit=0.30`、`aupro_thresholds=512`。
   - 统一记录全部 5 项指标（15 类宏平均 + 逐类明细）：`Rec@1%FPR`、`CalibRec`、`CalibFPR`、`P-AUROC`、`AUPRO`，同时注明骨干网络、输入分辨率与可训练参数量。
4. **权重选择与超参公平性**
   - 全 15 类使用各自统一超参数，禁止按测试集表现逐类调参或使用测试集选模（统一评测末轮权重 `last` 或按训练损失保存的权重）。
   - 各基线按其官方默认网络结构、优化器与训练轮数完整训练，不人为削减训练轮数。
5. **独立运行环境**
   - 建议为本项目创建独立的 Conda / Python 虚拟环境（Python >= 3.10，推荐 Python 3.12 + PyTorch CUDA）。若某个外部基线存在依赖冲突，建议为其单独建环境，避免污染主环境。
6. **产物留存与可复现校验**
   - 每次运行自动保存锁定后的完整配置 `config_resolved.yaml`、训练日志 `train.log`、权重断点与逐类 `result.json`，便于事后核查与断点续跑。

---

## 二、环境安装与数据准备

### 1. 创建环境并安装本项目

```bash
git clone <your-repo-url> CC-RefineNet
cd CC-RefineNet

conda create -n cc-refinenet python=3.12 -y
conda activate cc-refinenet

# 按本机 CUDA 版本安装 PyTorch（示例为 CUDA 12.4，可按需替换为官方对应版本）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

### 2. 准备 MVTec AD 数据集与本地 DINOv2 代码仓库

1. 下载并解压 [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) 数据集，确保目录下直接包含 `bottle/`、`cable/`、`capsule/` 等全部 15 个类别文件夹，将其路径记为 `DATA_ROOT`。
2. `src/cc_refinenet/backbone.py` 通过 `torch.hub.load(..., source="local")` 加载本地 DINOv2 仓库，请先克隆官方仓库（首次运行时会自动下载 `dinov2_vitl14` 预训练权重到本机 PyTorch Hub 缓存）：

```bash
git clone --depth 1 https://github.com/facebookresearch/dinov2.git third_party/dinov2
```

3. 设置本次复现使用的环境变量（也可以直接修改 `configs/default.yaml` 中的 `paths.data_root` 和 `paths.dinov2_repo`）：

```bash
export DATA_ROOT=/path/to/mvtec_anomaly_detection
export DINOV2_REPO=$(pwd)/third_party/dinov2
export CACHE_DIR=$(pwd)/cache
export GPUS="0"   # 多卡可设为例如 "0 1 2"
```

说明：首次提取全部 15 类的冻结 DINOv2 特征与 PatchCore 正常记忆库缓存约占用 51 GB 磁盘空间（保存在 `CACHE_DIR`）。提取完成后，后续全部 8 项消融会自动只读复用同一份缓存，无需重复提取。若本机已有现成特征缓存，直接将 `CACHE_DIR` 指向该目录即可。

### 3. 运行前自检（约 10 秒）

在仓库根目录执行单元测试与配置干跑检查：

```bash
python -m unittest discover -s tests -v
python scripts/run.py \
  --config configs/default.yaml \
  --set paths.data_root="$DATA_ROOT" \
  --set paths.dinov2_repo="$DINOV2_REPO" \
  --set paths.cache_dir="$CACHE_DIR" \
  --dry-run
```

如希望先单独提取全 15 类缓存再批量训练，可执行：

```bash
python scripts/run_all15.py \
  --config configs/default.yaml \
  --set paths.data_root="$DATA_ROOT" \
  --set paths.dinov2_repo="$DINOV2_REPO" \
  --set paths.cache_dir="$CACHE_DIR" \
  --cache-only --gpus $GPUS
```

---

## 三、Part A：8 项核心消融实验

全部 8 份配置文件内置在 `configs/` 下，严格单变量控制（每次仅关闭或替换一个组件，覆盖全 15 类，`fold=0, seed=42`）。

| 编号 | 实验名称 | 配置文件 | 改动点（相对完整版） |
|---:|---|---|---|
| 1 | `ablation_full_final` | `configs/default.yaml` | 完整模型（`SLICO-512`，`562,035` 可训练参数） |
| 2 | `ablation_patchcore_baseline` | `configs/ablations/patchcore_baseline.yaml` | 纯无监督正常记忆库底座（`0` 可训练参数） |
| 3 | `ablation_fixed_grid_22x22` | `configs/ablations/fixed_grid_22x22.yaml` | 将 `SLICO-512` 物理轮廓替换为固定规则网格 `22x22` |
| 4 | `ablation_no_dc_channel` | `configs/ablations/no_dc_channel.yaml` | 去掉无监督距离先验通道 `Dc`（`3072` 维纯语义输入） |
| 5 | `ablation_no_self_attention` | `configs/ablations/no_self_attention.yaml` | 去掉同图轮廓自注意力 |
| 6 | `ablation_no_prototypes` | `configs/ablations/no_prototypes.yaml` | 去掉内部 32 个可学习原型交叉注意力 |
| 7 | `ablation_no_geometry` | `configs/ablations/no_geometry.yaml` | 去掉 5 维轮廓位置/形状编码 |
| 8 | `ablation_no_max_pool` | `configs/ablations/no_max_pool.yaml` | 去掉轮廓最大池化（仅保留轮廓均值池化） |

顺序复现全部 8 项消融并自动汇总为 Markdown 表格：

```bash
COMMON_ARGS=(
  --set "paths.data_root=$DATA_ROOT"
  --set "paths.dinov2_repo=$DINOV2_REPO"
  --set "paths.cache_dir=$CACHE_DIR"
  --no-resume
  --gpus $GPUS
)

python scripts/run_all15.py --config configs/default.yaml --name ablation_full_final "${COMMON_ARGS[@]}" && \
python scripts/run_all15.py --config configs/ablations/patchcore_baseline.yaml "${COMMON_ARGS[@]}" && \
python scripts/run_all15.py --config configs/ablations/fixed_grid_22x22.yaml "${COMMON_ARGS[@]}" && \
python scripts/run_all15.py --config configs/ablations/no_dc_channel.yaml "${COMMON_ARGS[@]}" && \
python scripts/run_all15.py --config configs/ablations/no_self_attention.yaml "${COMMON_ARGS[@]}" && \
python scripts/run_all15.py --config configs/ablations/no_prototypes.yaml "${COMMON_ARGS[@]}" && \
python scripts/run_all15.py --config configs/ablations/no_geometry.yaml "${COMMON_ARGS[@]}" && \
python scripts/run_all15.py --config configs/ablations/no_max_pool.yaml "${COMMON_ARGS[@]}" && \
python scripts/summarize.py --output-dir outputs --save outputs/ablation_summary.md
```

可选附加消融：`configs/ablations/no_base_prior.yaml`（去掉正常参考底图 `D_base` 的纯端到端对照）也已预置，可按相同命令格式追加运行。

---

## 四、Part B：4 个同赛道基线对照实验

以下 4 个基线均属于**有监督/半监督像素级工业异常分割**赛道（均同时接收正常图像与缺陷像素掩码训练，输出像素级异常热力图），与本项目任务设定直接对齐。

### 1. 基线清单

| 编号 | 基线方法 | 来源 | 开源仓库与分支 | 同赛道特点 |
|---:|---|---|---|---|
| B1 | **SuperSimpleNet** | ICPR 2024 / JIM 2025 | `https://github.com/blaz-r/SuperSimpleNet`（`jims`） | 支持有监督模式，输入正常图 + 缺陷掩码，输出像素级异常图 |
| B2 | **BGAD** | CVPR 2023 | `https://github.com/xcyao00/BGAD`（`main`） | 边界引导半推拉对比学习，正常图 + 缺陷掩码训练，输出像素级异常图 |
| B3 | **PRN（PRNet）** | CVPR 2023（社区复现） | `https://github.com/xcyao00/PRNet`（`main`） | 多尺度原型残差网络，正常图 + 缺陷掩码训练，输出像素级异常图（引用时需注明 `xcyao00/PRNet` 复现版） |
| B4 | **SegDecNet** | Computers in Industry 2021 | `https://github.com/vicoslab/mixed-segdec-net-comind2021`（`master`） | 工业表面混合/有监督缺陷分割网络，输入正常图 + 缺陷掩码输出像素分割图 |

### 2. 拉取基线源码（置于 `baselines/`，已在 `.gitignore` 中忽略）

```bash
mkdir -p baselines
cd baselines

git clone --depth 1 https://github.com/blaz-r/SuperSimpleNet.git
git clone --depth 1 https://github.com/xcyao00/BGAD.git
git clone --depth 1 https://github.com/xcyao00/PRNet.git
git clone --depth 1 https://github.com/vicoslab/mixed-segdec-net-comind2021.git SegDecNet
cd ..
```

若本机访问 GitHub 需要临时代理，可在单条 `git clone` 命令前添加命令级环境变量 `HTTP_PROXY=... HTTPS_PROXY=...`。

### 3. 基线统一数据读取与评测模板

为每个基线编写独立入口脚本（如 `scripts/run_baseline_<name>.py`）时，需通过以下模板调用本项目的数据划分与评测算子，禁止改动原始数据生成逻辑：

```python
import numpy as np
import torch
import torch.nn.functional as F

from cc_refinenet.config import load_config
from cc_refinenet.data import discover_category, prepare_fold
from cc_refinenet.metrics import evaluate_predictions
from cc_refinenet.utils import set_deterministic

cfg = load_config(
    "configs/default.yaml",
    overrides=[f"paths.data_root={data_root}"],
)
set_deterministic(42, strict=False)
eval_size = int(cfg["data"]["image_size"])  # 518

split = discover_category(
    cfg["paths"]["data_root"],
    category,
    normal_seed=int(cfg["data"]["normal_seed"]),       # 42
    bank_fraction=float(cfg["data"]["bank_fraction"]), # 0.75
)
sample_index = {s.key: i for i, s in enumerate(split.all_samples)}
fold = prepare_fold(split, sample_index, fold_id=0, image_size=eval_size, noise_cfg=cfg["noise"])

# 1) 训练数据（唯一允许使用）：
#    正常图：split.bank_fit（掩码全 0）
#    缺陷图：fold.train_samples + fold.noisy_masks（30% 漏标；保存并核验 fold.noisy_mask_sha256）
#    若基线输入尺寸为 H_in x W_in：图像整图双线性 Resize，noisy_masks 整图最近邻 Resize，禁止 CenterCrop。

# 2) 推理输出（训练结束后的末轮权重）：
#    calib_maps: 对 split.calib 每张图预测并双线性插值至 (518, 518) -> float32 (N_calib, 518, 518)
#    test_maps : 对 fold.test_samples 每张图预测并双线性插值至 (518, 518) -> float32 (N_test, 518, 518)

# 3) 统一评测（与 CC-RefineNet 共用同一套测试掩码与算子）：
metrics = evaluate_predictions(
    test_maps,
    fold.test_masks,
    calib_normal_scores=calib_maps,
    fpr_limit=float(cfg["metrics"]["fpr"]),                    # 0.01
    aupro_fpr_limit=float(cfg["metrics"]["aupro_fpr_limit"]),  # 0.30
    aupro_thresholds=int(cfg["metrics"]["aupro_thresholds"]),  # 512
)
```

### 4. 结果落盘格式与复现核验清单

每个基线在每个类别上的结果建议写入 `outputs/baseline_<name>/<category>/fold0_seed42/result.json`，包含 `experiment_name`、`category`、`noisy_mask_sha256`、`trainable_params`、`backbone`、`input_size`、`metrics`，并汇总生成 `outputs/baseline_<name>/summary_15class.json`（15 类宏平均与逐类明细）。

完成实验后按以下 6 项逐条核验：

- [ ] 全部 8 项消融与基线实验均覆盖全部 15 个 MVTec AD 类别（`completed_categories == 15`）。
- [ ] 所有方法在每个类别上的 `noisy_mask_sha256` 与 `ablation_full_final` 完全一致。
- [ ] `split.calib` 与 `fold.test_samples` 未进入任何基线的训练 DataLoader、早停判断或选模逻辑。
- [ ] 所有测试异常图与校准异常图均未做 `CenterCrop`，均对齐至 `518x518` 后调用 `evaluate_predictions` 评测。
- [ ] 各基线均按其官方默认网络结构与完整轮数训练。
- [ ] 最终汇总表同时报告全部正向与负向指标（`Rec@1%FPR`、`CalibRec`、`CalibFPR`、`P-AUROC`、`AUPRO`、骨干名称、输入尺寸与可训练参数量）。
