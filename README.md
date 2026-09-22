# SCHL — Semi-supervised contrastive learning for formation heterogeneity characterization from dipole acoustic logging

> 本文仓库是论文 *Semi-supervised contrastive learning for formation heterogeneity characterization from dipole acoustic logging* 的开源代码。
> 核心模型 **PGSN（Physics-Guided Semi-supervised Siamese Network，物理引导半监督孪生网络）**：训练阶段用共享权重的孪生编码器对成对波形（压前/压后现场记录，或不同预设非均匀性水平的仿真记录）做相对关系学习；推理阶段只保留单塔编码器，**凭单次偶极阵列声波全波列即可输出相对非均匀性系数 f**，沿井深得到连续剖面 f(z)。

评价压裂效果时，同一深度用压前、压后记录各推理一次，取比值 **R = f_post / f_pre**，表征压裂引入的额外散射体密度差。

## 论文主要结果

| 评价 | 结果 |
|---|---|
| 仿真测试集（32 个岩性–流体组合，留出 k = 0.2/0.4/0.6/0.8） | f 与预设非均匀性水平 k 的 Pearson r 全部为正，范围 0.765–0.982，均值 0.893 ± 0.059 |
| 现场留出井 X3 | AUPRC 0.801 ± 0.064，归一化 AUPRC 0.592 ± 0.131；Otsu 自适应阈值 R_th = 2.6 |
| 消融（AUPRC_norm，相对全模型） | w/o Physics 0.363 ± 0.172（−38.7%）、w/o Semi-sup 0.467 ± 0.233（−21.1%）、w/o Augment 0.546 ± 0.143（−7.8%）、w/o Domain 0.551 ± 0.119（−6.9%） |
| 基线对比（AUPRC_norm） | 相对 ResNet-1D 提升 13.4%，相对 SE-ResNet-1D 提升 104.1%；Transformer 编码器 −0.052 ± 0.345、归一化波形能量差基线 −0.323，均低于随机水平 |

## 方法要点

- **物理先验层** `LightweightPhysicsExtractor`：8 通道原始波形 → **56 通道**参数无关声学属性（原始波形 / 21 点滑动 RMS / Hilbert 包络 / 包络斜率 / 瞬时频率 / 对数包络 / 包络平方，各 8 通道），保留波形形态的同时显式描述包络与频率演化。
- **共享编码器** `SharedEncoder`：1×1 卷积 stem + 可学习位置编码投影到 96 维 → 4 个混合局部–全局注意力块 `HybridEncoderBlock`（空洞 depthwise 卷积 k=7 / d=2 + 4 头自注意力 + SwiGLU 前馈，隐藏维 256；RMSNorm、LayerScale(0.1)、随机深度 0→0.1）。
- **聚合与输出**：全局平均池化与全局最大池化拼接（192→96，无偏置）→ SE 风格通道门控（96→24→96）得隐表示 h → 标量头输出 **ln f**，`f = exp(ln f) > 0`；对数空间建模使 `ln R = ln f_post − ln f_pre` 梯度对称。
- **域对抗分支**：h 经梯度反转层（GRL）+ MLP 做源域分类，仅训练期使用，单信号推理时移除。
- **损失函数** `CombinedLoss`：对比排序 L_ct（以 d = (R−1)² 为度量的 margin ranking）+ 非对称推开 L_ps（正样本上推 `softplus(−ln R)`，负样本 SmoothL1 锚定 ln R = 0）+ 域对抗 L_dm + 双分支深度平滑 L_sm,a / L_sm,b（抑制孤立跳变，只作用于真实井样本）+ 比值软上限正则 L_reg（softplus 上尾惩罚，λ_reg = 0.05 固定）。
- **半监督伪标签**：MC Dropout（`mc_n_forward = 2`）估计预测均值与不确定性，高均值低方差样本作伪正、低均值低方差样本作伪负（p_top ≈ 10%、p_bottom ≈ 35%），伪标签贡献按 ramp-up 逐步放大。
- **训练与选型**：梯度裁剪 1.0；仅以验证集 AUPRC_norm 选优，早停 patience = 15；验证/测试集提前按井锁定，测试集不参与模型选择与超参搜索。
- **超参优化** `v2/`：Optuna 多变量 TPE，目标为验证集 AUPRC_norm，最优值落在搜索边界时自动外扩并重搜。`v1/config.py` 中的默认超参即论文 Table III 的优化取值。

## 数据

- **仿真数据**：8 种岩性 × 4 种孔隙流体 = 32 个组合，每组 11 个等间隔预设非均匀性水平 k = 0.0–1.0（k = 0 为均匀背景）。k = 0.2/0.4/0.6/0.8 四个水平留出作测试，其余 7 个水平用于构造训练对。正演耦合固体力学、井内流体压力声学与 Darcy 渗流；记录窗 8 ms，按现场采样间隔重采样为 0.036 ms / 400 点并零填充。
- **现场数据**：同一深度压前/压后成对偶极阵列声波记录，配独立解释的压裂层段标注（不给单条记录绝对非均匀性目标）。按井划分以防泄漏：X1/X5/X6 训练，X2/X4 验证，X3 为现场测试井；同一口井的有标签与无标签记录归入同一子集。
- **配对构造**：仿真——同组合低 k 记录作 x_a、高 k 记录作 x_b（非均匀性增强，正对），同水平自配对（近似不变，负对）；现场——压前作 x_a、压后作 x_b，解释为压裂段的为正对，非压裂段为负对，训练井中无标签的压前/压后对留给半监督。
- **动态波形增强**（训练期各项独立采样，可同时生效或全不生效）：通道丢弃、幅度相关噪声（σ₀ = 0.005）、随机幅度缩放 [0.95, 1.05]、时间弯折、时间抖动（±5 采样循环位移）、频带掩蔽。

## 项目结构

```
SCHL/
├── v1/                          # 主模型：半监督训练 + 单信号推理（默认入口）
│   ├── config.py                # TrainConfig，默认值即论文 Table III 优化超参
│   ├── model.py                 # PhysicsGuidedSiameseNet / SharedEncoder / LightweightPhysicsExtractor
│   │                            #   / HybridEncoderBlock / AdaptiveFusionPool / ChannelGate / DomainClassifier
│   ├── loss.py                  # CombinedLoss 组合损失 + MC Dropout 伪标签生成
│   ├── dataset.py               # 有标签 / 无标签数据集（每个 .npy 文件视为一个域）
│   ├── train.py                 # 半监督训练入口（伪标签更新 + 域对抗 + 早停）
│   ├── evaluate.py              # 现场井段批量推理与 f / R 曲线绘制
│   ├── single_signal_model.py   # 从孪生 checkpoint 拆出单塔编码器 → single_encoder.pth
│   ├── metrics.py               # 按井宏平均 AUPRC 与 AUPRC_norm
│   ├── lr_scheduler.py          # 余弦退火重启 + warmup
│   ├── noise_augmentation.py    # GPU 向量化波形增强
│   └── Data/                    # trainDatas / validateDatas / testDatas / no_label（数据不入库）
├── v2/                          # Optuna 超参优化
│   ├── hpo_search.py            # 目标函数、自适应搜索循环、命令行入口
│   ├── boundary.py              # 搜索空间定义、边界检测与范围扩展
│   └── scan_trials.py           # trial 结果扫描对比
├── CrossValidation/             # 留一井交叉验证（对固定划分评估方差的补充实验）
│   ├── cross_validate.py        # 6 折留一井入口（留出井的无标签数据同步剔除）
│   ├── domain_shift_analysis.py # MMD / 域分类器置信度 / t-SNE 域偏移分析
│   ├── visualize_cv_results.py  # 交叉验证结果可视化
│   └── config/model/train/loss/metrics/dataset/... （与 v1 对应的独立副本）
├── experiments/                 # 消融与基线对比
│   ├── run_ablation_baseline.py # Full + 4 项消融 + ResNet-1D / SE-ResNet-1D / Transformer / 传统能量差基线
│   ├── plot_training_curves.py  # 训练曲线
│   └── visualize_ablation_results.py  # 消融与基线结果图
├── attribution_analysis/        # 波形归因：Integrated Gradients / Grad×Input / 物理通道归因 / 滑窗遮挡
├── fR_depth_curves/             # 各井 f、R 深度曲线（期刊风格出图）
├── k_f相关性检验/               # k–f 相关性（Pearson / Spearman）与配套出图脚本
├── seismic/                     # 声波处理工具：STC、频散分析、数据类、LSP 工具
├── visualization/               # 通用可视化：数据集、网络层输出、AUPRC、增强效果、统一配色
├── datas/code/                  # 数据预处理脚本（现场 / 仿真 / 混合 / 标注 / 查看）
├── tools/                       # 现场压裂数据提取、仿真数据标准化
├── requirements.txt
├── CITATION.cff
├── LICENSE                      # CC BY-NC-ND 4.0
└── README.md
```

## 环境

- Python ≥ 3.9，PyTorch ≥ 2.0，CUDA ≥ 11.8（本工作使用 conda 环境 `FDEM312`，PyTorch 2.11 + CUDA 12.8）
- 主要依赖：`numpy`、`scipy`、`pandas`、`scikit-learn`、`matplotlib`、`seaborn`、`tqdm`、`optuna`（超参搜索）、`numba`（STC / 频散加速）

```bash
git clone https://github.com/jingerhuang/SCHL.git
cd SCHL
pip install -r requirements.txt
```

## 快速开始

### 1. 训练主模型

```bash
python v1/train.py                              # 默认配置（超参已置为 HPO 最优）
python v1/train.py --epochs 200 --lr 5e-4 --batch_labeled 128
python v1/train.py --config_file v1/outputs/final_config.json
python v1/train.py --cpu
```

每轮先用 MC Dropout 更新无标签样本伪标签，再重建井级采样权重做有标签 + 伪标签联合训练；以验证集 `AUPRC_norm` 早停并保存 `v1/outputs/best_model.pth`，训练结束自动推理现场井段并输出 f / R 曲线。

### 2. 拆出单塔编码器（单信号推理）

```bash
python v1/single_signal_model.py \
    --checkpoint v1/outputs/best_model.pth \
    --output v1/outputs/single_encoder.pth
```

```python
from v1.single_signal_model import load_single_encoder
model = load_single_encoder('v1/outputs/single_encoder.pth', device='cuda')
f = model.get_f(waveforms)      # waveforms: (N, 8, 400) → 相对非均匀性系数 f
```

### 3. 超参搜索

```bash
python -m v2.hpo_search --n-trials 50 --epochs 30
python -m v2.hpo_search --config v2/outputs/best_config.json --epochs 100   # 以最优配置重训
```

### 4. 留一井交叉验证

```bash
python CrossValidation/cross_validate.py                    # 全部 6 折
python CrossValidation/cross_validate.py --max_folds 1 --epochs 2   # 冒烟测试
python CrossValidation/domain_shift_analysis.py             # 域偏移分析
```

### 5. 消融、基线与归因

```bash
python experiments/run_ablation_baseline.py --quick         # 1 seed / 60 epochs 快速验证
python experiments/run_ablation_baseline.py --baseline SEResNet1D --seeds 2024720707 42 10489
python attribution_analysis/run_attribution.py              # 集成梯度 / 遮挡归因
```

### 6. 出图

```bash
python fR_depth_curves/plot_fR_depth_curves.py              # 各井 f / R 深度曲线
python k_f相关性检验/k_f_correlation.py                     # k–f 相关系数与报告 CSV
python k_f相关性检验/plot_pearson_heatmap.py                # 其余 plot_*.py 读取该 CSV 出图
```

## 数据格式

- **有标签样本**：`.npy`，object 数组，每项 `[pre_waveform(8×400), post_waveform(8×400), label]`；`label > 0.5` 记为压裂段（正对），`label < 0.5` 记为非压裂段（负对），`label < 0` 表示不计入配对监督。
- **无标签样本**：`.npy`，object 数组 `(N, 2)` 或稠密数组 `(N, 2, 8, 400)`，只取 pre/post。
- 每个 `.npy` 文件视为一个**域**：一口现场井，或一种「岩性_流体」仿真组合；域 ID 供域对抗与平滑损失使用。
- 波形为 8 通道偶极阵列记录，采样间隔 36 μs，400 采样点；模型内部输入为 `concat[pre(8ch), post(8ch)] → (B, 16, 400)`，进入编码器前各自做最大绝对值归一化。

## 论文图表的对应脚本

| 论文内容 | 脚本 |
|---|---|
| Fig. 5 页岩–石油模型不同 k 的阵列波形 | `k_f相关性检验/plot_shale_oil_waveform_kf.py` |
| Fig. 6 动态波形增强示例 | `visualization/plot_noise_augmentation.py` |
| Fig. 7–8 留出 k 水平的 f 分布、f–k 相关性 | `k_f相关性检验/`（`k_f_correlation.py` 产出的 `correlation_report.csv` 及配套出图脚本） |
| Fig. 9 消融与基线 AUPRC / AUPRC_norm | `experiments/run_ablation_baseline.py` + `visualize_ablation_results.py` |
| Fig. 10 现场测试井的常规曲线、slowness 与 f / R | `fR_depth_curves/plot_fR_depth_curves.py`、`v1/evaluate.py` |
| Fig. 11–12 波形归因图 | `attribution_analysis/run_attribution.py` |
| Table III 超参数搜索范围与取值 | `v2/`（搜索）+ `v1/config.py`（取值） |

## 数据与保密说明

出于油田保密协议，`datas/field`、`datas/simulation`、`datas/preprocess`、`datas/toow` 等原始与预处理数据，以及模型权重（`*.pth`）、`.npy/.npz/.csv` 数据文件均被 `.gitignore` 忽略，不随仓库公开。仿真数据可向通讯作者合理索取，现场测井数据因商业保密不公开。现场井名在对外一律以 X1…Xn 表示；井名映射模块 `well_alias.py` 与涉密井名信息耦合，不随仓库发布，因此 `v1/evaluate.py`、`CrossValidation/`、`fR_depth_curves/`、`datas/code/show_data.py` 等引用现场井名的脚本需先就地提供同名模块再运行。

## 引用

```bibtex
@article{li2026formationheterogeneity,
  title  = {Semi-supervised contrastive learning for formation heterogeneity characterization from dipole acoustic logging},
  author = {Li, Yuhao and Kong, Fantong and Wen, Yuyao and Wang, Xiongwei and Luo, Mingzhang and Hei, Chuang},
  year   = {2026},
  note   = {Manuscript}
}
```

机器学习相关方法与工具引用：Siamese/对比学习 [Hadsell et al., 2006]、域对抗 [Ganin et al., 2016]、MC Dropout [Gal & Ghahramani, 2016]、Optuna/TPE [Akiba et al., 2019; Bergstra et al., 2011]、Otsu 阈值 [Otsu, 1979]、Integrated Gradients [Sundararajan et al., 2017]。

## 许可证

本项目采用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) 许可证发布：允许在注明出处的前提下分享原始代码，不允许商业使用与修改后再分发衍生作品。详见 [LICENSE](LICENSE)。

## 联系方式

- Email: liyuhao2024@163.com
- GitHub: [jingerhuang](https://github.com/jingerhuang)
- Repository: [https://github.com/jingerhuang/SCHL](https://github.com/jingerhuang/SCHL)
