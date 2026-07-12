# PhytoExpr

基于深度学习的植物基因表达预测模型，使用 **CNN + Stacking 集成** 和 **Transformer** 两种方法，从启动子和终止子 DNA 序列同时预测基因表达水平（TPM）和物种分类（17 个物种）。

---

## 目录结构

```
PhytoExpr_2024_PNAS/
├── data/                                    # 原始数据和数据预处理
│   ├── select_data.py                       # 数据筛选脚本
│   ├── work.sh                              # 数据预处理提交脚本
│   └── data3.csv                            # 预处理后的输入数据（需自行准备）
├── code/
│   ├── 1_RNA-Seq/                           # RNA-Seq 数据获取与处理
│   ├── 2_prepare_data_for_PhytoExpr/        # 数据预处理（one-hot 编码等）
│   ├── 3.1_training_and_testing_CNN_stacking2/   # 方法一：CNN + Stacking
│   │   ├── archi_conv.py                    # 6 种 CNN 架构定义（CmDn 系列）
│   │   ├── deep_learning_pro_ter.py         # 单模型训练脚本
│   │   ├── make_prediction.py               # 用训练好的 CNN 预测所有数据
│   │   ├── make_ensemble_model.py           # 构建 Stacking 集成模型
│   │   ├── merge_predictions.py             # 合并预测结果
│   │   ├── command_file_gpu0                # GPU0 训练命令（超参数搜索阶段）
│   │   ├── command_file_gpu1                # GPU1 训练命令（最优超参数阶段）
│   │   ├── 1.Run_deep_learning.sh           # 批量训练启动脚本
│   │   ├── 2.Run_make_prediction.sh         # 批量预测启动脚本
│   │   └── stat/
│   │       ├── 4.evaluate_ensemble.py       # 集成模型评估脚本
│   │       ├── evaluation_report.txt        # 评估报告
│   │       ├── evaluation_tpm.png           # TPM 预测可视化
│   │       └── evaluation_species.png       # 物种分类可视化
│   ├── 3.2_traning_and_testing_transformer2/    # 方法二：Transformer
│   │   ├── model_archi.py                   # Transformer 架构定义
│   │   ├── transformer.py                   # 模型训练脚本
│   │   ├── command_file_gpu0                # 训练命令列表
│   │   ├── Run_script.sh                    # 批量训练启动脚本
│   │   └── stat/
│   │       ├── plot_training.py             # 训练过程可视化
│   │       └── training_process.png         # 训练曲线图
│   ├── 4.1_occlusion_for_CNN_stacking/      # CNN 遮挡实验（重要性分析）
│   ├── 4.2_occlusion_for_transformer/       # Transformer 遮挡实验
│   ├── 5_overlap_between_importance_scores_with_other_features/  # 特征重要性交叉验证
│   └── 6_in_silico_evolution/              # 计算机模拟进化
└── README.md
```

---

## 整体流程

PhytoExpr 包含两条并行的建模路线，共同完成从 DNA 序列到基因表达预测的任务：

### 方法一：CNN + Stacking 集成

```
data4.csv ← data.csv
       ↓
generate_commands_random.py
  · 6 种架构：C2D2, C2D3, C3D2, C3D3, C4D2, C4D3
  · 6 种超参数：filters, kernel_size, padding, dilation_rate, pool_size, dropout
  · 随机 200 组 + 人工 100 组 = 300 组超参数组合
       ↓
command_file_gpu0（300 条训练命令）
       ↓
deep_learning_pro_ter.py 批量训练 → SUMMARY_FILE_1
       ↓
结果整理 → hyperparameter_optimization.txt
       ↓
训练随机森林 → 预测全部超参数组合精度 → 选出最优 300 组
       ↓
command_file_gpu1（300 条训练命令）
       ↓
deep_learning_pro_ter.py 批量训练 → SUMMARY_FILE_2
       ↓
  species_acc 降序 top 15
  tpm_mse    升序 top 15
  ─────────────────────
  共 27 个 CNN 作为集成学习基础层
       ↓
make_prediction.py × 27
  → 27 个 tpm.csv + 27 个 species.csv
       ↓
make_ensemble_model.py
  · 第一层：27 个 CNN 子模型
  · 第二层：线性回归（TPM）+ 平均融合（物种分类）
       ↓
最终 CNN Stacking 集成模型 .h5
```

### 方法二：Transformer

```
data3.csv（one-hot 编码 DNA 序列）
       ↓
Transformer 模型训练（transformer.py）
  · Stem       → 初始卷积 + 残差 + 4× 池化下采样
  · Conv Tower → 多层卷积-残差-池化，滤波器指数增长
  · Transformer → 多头自注意力编码器 + MLP (FFN)
  · Output Head → Cropping → Conv1D → Flatten → Dense
       ↓
多任务学习（同时输出 TPM 和物种分类）
  · tpm_output     → Dense(1, ReLU)     — 回归
  · species_output → Dense(17, Softmax) — 分类
       ↓
最终 Transformer 模型 .h5
```

---

## 两种方法对比

| 特性 | CNN + Stacking | Transformer |
|------|---------------|-------------|
| **核心思路** | 多 CNN 集成，超参数搜索 | 单模型，注意力机制 |
| **架构数量** | 27 个子模型（来自 6 种基础架构） | 1 个模型 |
| **关键模块** | Conv1D → MaxPool → Dense | Stem → ConvTower → MHA → MLP |
| **超参数选择** | 随机搜索 + 随机森林预测 | 手动配置 |
| **集成方式** | Stacking（线性回归 + 平均） | 无需集成 |
| **任务类型** | TPM 回归 + 物种分类（多任务） | TPM 回归 + 物种分类（多任务） |
| **物种数** | 17 | 17 |
| **输入长度** | 10,000 bp（one-hot: 10000×4） | 10,000 bp（one-hot: 10000×4） |

---

## 方法一：CNN 架构说明

所有 CNN 架构定义在 [`archi_conv.py`](code/3.1_training_and_testing_CNN_stacking2/archi_conv.py)，共 6 种，命名规则为 **C{m}D{n}**：

| 架构 | 卷积块数 | 全连接隐藏层数 | 说明 |
|------|---------|--------------|------|
| **C2D2** | 2 | 1 | 最轻量 |
| **C2D3** | 2 | 2 | 中等 |
| **C3D2** | 3 | 1 | 中等 |
| **C3D3** | 3 | 2 | 较重 |
| **C4D2** | 4 | 1 | 较重 |
| **C4D3** | 4 | 2 | 最重，参数最多 |

每个卷积块结构：`2 × Conv1D(ReLU) → MaxPooling1D → Dropout`

模型的三个输出模式：
- `tpm` — 仅 TPM 回归（输出 1 个神经元，ReLU 激活）
- `species` — 仅物种分类（输出 17 个神经元，Softmax 激活）
- `both` — 多任务学习（同时输出 TPM + 物种）

---

## 方法二：Transformer 架构说明

架构定义在 [`model_archi.py`](code/3.2_traning_and_testing_transformer2/model_archi.py)，约 **14.5M** 参数，55 MB：

```
Input (10000×4)
    │
    ▼
  Stem
  ├── Conv1D (256 filters, kernel=15)
  ├── 1×1 Conv 分支 + BatchNorm + GELU
  ├── 残差连接
  └── 4× MaxPooling → (2500×256)
    │
    ▼
  Conv Tower（多层）
  ├── 5×1 Conv → 1×1 Conv → 残差 → 池化
  └── 滤波器指数增长：dim/2 → dim
    │
    ▼
  Multi-Head Self-Attention
  ├── LayerNorm → MHA → Dropout → 残差
  └── MLP: LayerNorm → Dense(dim×2) → ReLU → Dense(dim) → Dropout → 残差
    │
    ▼
  Output Heads
  ├── tpm_output:     Cropping → Conv1D → Flatten → Dense(1, ReLU)
  └── species_output: Cropping → Conv1D → Flatten → Dense(17, Softmax)
```

- **Stem**：初始大卷积核（kernel=15）捕获长程模式，残差连接稳定训练
- **Conv Tower**：渐进式下采样，滤波器数量指数增长，逐步抽象特征
- **Transformer Encoder**：多头自注意力捕获全局依赖关系
- **MLP (FFN)**：两层全连接，中间维度翻倍，GELU 激活

---

## 集成模型性能（CNN Stacking）

| 模型 | TPM MSE ↓ | Pearson R ↑ | 物种准确率 ↑ |
|------|----------|-------------|-------------|
| C3D3（单模型） | 0.2545 | 0.6859 | 81.92% |
| C4D3（单模型） | 0.2710 | 0.6623 | 80.93% |
| **Stacking Ensemble** | **0.2353** | **0.7001** | **84.44%** |

> Stacking 集成策略：第一层 27 个 CNN 子模型，第二层 TPM 用线性回归融合，物种用平均投票。

---

## 使用方式

### 环境配置

```bash
conda create -n phytoexpr python=3.x
conda activate phytoexpr
pip install tensorflow keras numpy pandas scikit-learn
```

GPU 推荐（RTX 4090 / 24GB VRAM），需 CUDA 11.8+。

### 数据准备

```bash
cd data
bash work.sh          # 生成 data3.csv
```

### 方法一：运行 CNN + Stacking

```bash
cd code/3.1_training_and_testing_CNN_stacking2

# 阶段1：超参数搜索（GPU0）
bash 1.Run_deep_learning.sh    # 执行 command_file_gpu0 中的 300 条命令

# 阶段2：最优超参数训练（GPU1）
# 使用随机森林选出的最优 300 组，执行 command_file_gpu1

# 阶段3：生成预测
bash 2.Run_make_prediction.sh  # 27 个 CNN 分别预测

# 阶段4：构建集成模型
python make_ensemble_model.py 0 <model_dir>

# 阶段5：评估
cd stat && python 4.evaluate_ensemble.py
```

### 方法二：运行 Transformer

```bash
cd code/3.2_traning_and_testing_transformer2

# 训练
bash Run_script.sh             # 执行 command_file_gpu0 中的训练命令
# 或直接运行：
python transformer.py 0 all pro+ter median div1 1 4000 6000 128 128 both 1.0 <archi_params...>

# 可视化训练过程
cd stat && python plot_training.py
```

---

## 依赖环境

- Python 3.x
- TensorFlow / Keras
- NumPy, Pandas, scikit-learn
- CUDA 11.8 + cuDNN（GPU 训练）
- GPU：NVIDIA RTX 4090 或同等（24GB VRAM）

---

## 引用

If you use this code, please cite the original PhytoExpr paper (PNAS 2024).
