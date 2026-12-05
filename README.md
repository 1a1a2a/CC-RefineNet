# CC-RefineNet

基于**零参数自适应物理轮廓划分（SLICO-512）**与**单阶段轮廓对比 Transformer（562K 可训练参数）**的工业表面缺陷分割工程，面向 MVTec AD 全 15 类、30% 随机漏标及未见缺陷类型留出评测协议，严格保证测试集零泄露。

## 方法流程

1. **前置固定输入**：
   - 冻结 `DINOv2 ViT-L/14` 提取第 `8 / 10 / 12` 层多尺度语义特征 `(3072, 37, 37)`；
   - 仅利用 75% 正常训练图构建 `PatchCore` 正常记忆库，产出距离先验通道 `Dc` 与平滑底图 `D_base`（应对未见缺陷类型）；
   - 在 `518x518` 原图上运行零参数自适应超像素 `SLICO-512`，按物体与缺陷物理边界划分为约 512 个不规则轮廓（替代固定规则网格切块），并提取 5 维轮廓位置/形状描述。
2. **核心网络（`CCRefineNet`，共 `562,035` 可训练参数）**：
   - `1x1` 通道压缩（`3073 -> 96`）并上采样至 `148x148`；
   - 按真实不规则轮廓掩码做精确向量化 `Mean + Max` 池化，拼接轮廓位置/形状编码后融合为 `K` 个轮廓 Token `(K, 96)`；
   - 2 层轮廓对比 Transformer：每层依次执行**内生 32 个可学习原型交叉注意力**与**同图轮廓自注意力**；
   - 末层零初始化线性头输出每个轮廓的残差修正值 `Δl_k`。
3. **残差直出与训练**：
   - 按轮廓像素索引将 `Δl_k` 贴回 `518x518` 原图并叠加 `D_base` 直接输出异常图，无需二阶段解码器或后处理；
   - 单阶段端到端采用 PU-safe 均衡二分类损失训练（已标注像素为正，高分未标注区域屏蔽防误罚，正常图全图与缺陷图低分安全背景为负）。

## 目录结构

```text
CC-RefineNet/
├── pyproject.toml                  # 依赖声明
├── configs/
│   ├── default.yaml                # 最终定型默认配置（SLICO-512，562K）
│   └── ablations/                  # 一键复现全部单项消融配置
│       ├── patchcore_baseline.yaml # 纯无监督正常记忆库对照
│       ├── fixed_grid_22x22.yaml   # 替换 SLICO-512 为固定网格 22x22
│       ├── no_self_attention.yaml  # 去掉同图轮廓自注意力
│       ├── no_prototypes.yaml      # 去掉内部可学习原型对比
│       ├── no_geometry.yaml        # 去掉轮廓位置/形状编码
│       ├── no_max_pool.yaml        # 去掉轮廓最大池化
│       ├── no_dc_channel.yaml      # 去掉距离先验通道 Dc
│       └── no_base_prior.yaml      # 去掉正常参考底图（纯端到端）
├── src/cc_refinenet/
│   ├── config.py                   # YAML 继承、命令行覆写与校验
│   ├── data.py                     # MVTec AD 全 15 类划分与 30% 漏标生成
│   ├── backbone.py                 # 冻结 DINOv2 特征提取、正常记忆库与缓存
│   ├── contours.py                 # 整图轮廓划分（SLICO / SLIC / Felzenszwalb / Watershed / Grid）
│   ├── model.py                    # 单阶段 CCRefineNet（562,035 参数）
│   ├── metrics.py                  # 严格评测指标（Rec@1%FPR、校准阈值部署点、P-AUROC、AUPRO）
│   ├── engine.py                   # PU-safe 单阶段训练、断点续训与评测引擎
│   └── utils.py                    # 确定性种子、原子写盘、哈希与日志
├── scripts/
│   ├── run.py                      # 单类训练与评测入口
│   ├── run_all15.py                # 多 GPU 全 15 类并行调度与自动汇总
│   └── summarize.py                # 汇总多次实验结果为 Markdown 表格
└── tests/
    └── test_pipeline.py            # 单元测试与端到端 CPU 烟雾测试
```

## 快速开始

检查配置解析与计划单元（不启动训练）：

```bash
python scripts/run.py --config configs/default.yaml --dry-run
```

运行单类实验：

```bash
python scripts/run.py --config configs/default.yaml --category bottle --device cuda:0
```

在多张 GPU 上并行跑完全 15 类（可通过 `--set paths.cache_dir=...` 复用已有特征缓存）：

```bash
python scripts/run_all15.py --config configs/default.yaml --name cc_refinenet_final --no-resume --gpus 1 3 4
```

运行单项消融实验（以替换固定网格为例）：

```bash
python scripts/run_all15.py --config configs/ablations/fixed_grid_22x22.yaml --no-resume --gpus 1 3 4
```

汇总全部实验结果并运行单元测试：

```bash
python scripts/summarize.py --output-dir outputs
python -m unittest discover -s tests -v
```
