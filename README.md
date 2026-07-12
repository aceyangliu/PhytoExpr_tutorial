# PhytoExpr

基于深度学习的植物基因表达预测模型，使用 CNN + Stacking 集成学习，从启动子和终止子 DNA 序列同时预测基因表达水平（TPM）和物种分类。

---

## 目录结构

```
PhytoExpr_2024_PNAS/
├── data/                          # 原始数据和数据预处理脚本
│   ├── select_data.py             # 数据筛选脚本
│   ├── work.sh                    # 数据预处理提交脚本
│   └── data3.csv                  # 预处理后的输入数据（需自行准备）
├── code/
│   ├── 1_RNA-Seq/                 # RNA-Seq 数据获取与处理
│   ├── 2_prepare_data_for_PhytoExpr/  # 数据预处理（one-hot 编码等）
│   ├── 3.1_training_and_testing_CNN_stacking2/  # CNN + Stacking 主流程
│   │   ├── archi_conv.py              # 6 种 CNN 架构定义（CmDn 系列）
│   │   ├── deep_learning_pro_ter.py   # 单模型训练脚本（接收命令行超参数）
│   │   ├── make_prediction.py         # 用训练好的 CNN 预测所有数据
│   │   ├── make_ensemble_model.py     # 构建 Stacking 集成模型
│   │   ├── merge_predictions.py       # 合并预测结果
│   │   ├── command_file_gpu0          # GPU0 训练命令列表（超参数搜索阶段）
│   │   ├── command_file_gpu1          # GPU1 训练命令列表（最优超参数阶段）
│   │   ├── 1.Run_deep_learning.sh     # 批量训练启动脚本
│   │   ├── 2.Run_make_prediction.sh   # 批量预测启动脚本
│   │   └── stat/
│   │       ├── 4.evaluate_ensemble.py     # 集成模型评估脚本
│   │       ├── evaluation_report.txt      # 评估报告
│   │       ├── evaluation_tpm.png         # TPM 预测可视化
│   │       └── evaluation_species.png     # 物种分类可视化
│   ├── 3.2_traning_and_testing_transformer2/  # Transformer 模型（对比实验）
│   │   ├── transformer.py             # Transformer 模型定义
│   │   ├── model_archi.py             # 模型架构配置
│   │   ├── command_file_gpu0          # 训练命令列表
│   │   └── stat/
│   │       ├── plot_training.py       # 训练过程可视化
│   │       └── training_process.png   # 训练曲线图
│   ├── 4.1_occlusion_for_CNN_stacking/     # CNN 遮挡实验（重要性分析）
│   ├── 4.2_occlusion_for_transformer/      # Transformer 遮挡实验
│   ├── 5_overlap_between_importance_scores_with_other_features/  # 特征重要性交叉验证
│   └── 6_in_silico_evolution/              # 计算机模拟进化
└── README.md
```

---

## 整体流程

```
data4.csv ← data.csv
       ↓
generate_commands_random.py
  随机生成 CNN 训练命令
  · 6 种架构：C2D2, C2D3, C3D2, C3D3, C4D2, C4D3
  · 6 种超参数：filters, kernel_size, padding, dilation_rate, pool_size, dropout
  · 随机 200 组 + 人工 100 组
       ↓
300 条训练命令 → command_file_gpu0
       ↓
deep_learning_pro_ter.py（GPU0 批量训练）
       ↓
SUMMARY_FILE_1 → 结果整理 → hyperparameter_optimization.txt
       ↓
训练随机森林，预测全部超参数组合的模型精度
       ↓
选出最优 300 组 → command_file_gpu1
       ↓
deep_learning_pro_ter.py（GPU1 批量训练）
       ↓
SUMMARY_FILE_2
       ↓
  按 species_acc 降序取 top 15
  按 tpm_mse  升序取 top 15
  ─────────────────────────
  共 27 组作为集成学习基础层
       ↓
make_prediction.py × 27
  → 27 个 tpm.csv + 27 个 species.csv
       ↓
整合所有结果（.csv + .h5）
       ↓
make_ensemble_model.py
  → 最终 Stacking 集成模型 .h5
```

---

## CNN 架构说明

所有架构定义在 [`archi_conv.py`](code/3.1_training_and_testing_CNN_stacking2/archi_conv.py) 中，共 6 种：

| 架构 | 卷积块数 | 全连接隐藏层数（每分支） | 总层数 |
|------|---------|----------------------|--------|
| **C2D2** | 2 | 1 | 较少 |
| **C2D3** | 2 | 2 | 中等 |
| **C3D2** | 3 | 1 | 中等 |
| **C3D3** | 3 | 2 | 较多 |
| **C4D2** | 4 | 1 | 较多 |
| **C4D3** | 4 | 2 | 最多 |

每个卷积块 = 2 × Conv1D (ReLU) → MaxPooling1D → Dropout

模型支持三种输出模式：
- `tpm` — 仅 TPM 回归（输出 1 个神经元，ReLU 激活）
- `species` — 仅物种分类（输出 17 个神经元，Softmax 激活）
- `both` — 多任务学习（同时输出 TPM 和物种）

---

## 集成模型性能

| 模型 | TPM MSE | TPM Pearson R | 物种准确率 |
|------|---------|---------------|-----------|
| C3D3（单模型） | 0.2545 | 0.6859 | 81.92% |
| C4D3（单模型） | 0.2710 | 0.6623 | 80.93% |
| **Ensemble（集成）** | **0.2353** | **0.7001** | **84.44%** |

> 集成策略：第一层为 27 个 CNN 子模型，第二层使用线性回归（TPM）和平均融合（物种分类）。

---

## 使用方式

### 1. 数据准备

```bash
# 确保 data/data3.csv 存在（DNA 序列 + TPM + 物种标签）
cd data
bash work.sh
```

### 2. 超参数搜索（GPU0）

```bash
cd code/3.1_training_and_testing_CNN_stacking2
# 按顺序执行 command_file_gpu0 中的训练命令
bash 1.Run_deep_learning.sh
```

### 3. 最优超参数训练（GPU1）

```bash
# 使用随机森林筛选后的最优 300 组超参数
# 按顺序执行 command_file_gpu1 中的训练命令
```

### 4. 生成预测结果

```bash
bash 2.Run_make_prediction.sh
```

### 5. 构建集成模型

```bash
python make_ensemble_model.py <GPU_ID> <model_dir>
```

### 6. 评估

```bash
cd stat
python 4.evaluate_ensemble.py
```

---

## 依赖环境

- Python 3.x
- Keras / TensorFlow
- NumPy, Pandas, scikit-learn
- GPU（推荐）

---

## 引用

If you use this code, please cite the original PhytoExpr paper (PNAS 2024).
