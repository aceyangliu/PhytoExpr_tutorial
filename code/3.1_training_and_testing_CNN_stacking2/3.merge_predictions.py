# =============================================================================
# merge_predictions.py
# 将 make_prediction.py 输出的单个模型CSV合并为 true_and_predicted_tpm.csv
#
# 当前场景：2个CNN模型，无交叉验证 → 输出只有2个预测列，无fold分块
# =============================================================================

import pandas as pd
import numpy as np
import os

# ==================== 配置 ====================
PREDICTION_DIR = '.'                    # make_prediction.py 输出CSV的目录
DATA4_PATH = '../../data/data3.csv'    # 原始数据文件
OUTPUT_FILE = 'true_and_predicted_tpm.csv'

# ==================== 1. 加载原始数据 ====================
if os.path.exists('data3.pickle'):
    import pickle
    with open('data3.pickle', 'rb') as f:
        data = pickle.load(f)
else:
    data = pd.read_csv(DATA4_PATH)

data['index_main'] = range(data.shape[0])

# log10变换 median
if 'median' in data.columns:
    data['median'] = np.log10(data['median'] + 1)

print(f"基础数据: {data.shape[0]} 行, {data.shape[1]} 列")

# ==================== 2. 收集所有预测CSV ====================
tpm_files = []
for root, dirs, files in os.walk(PREDICTION_DIR):
    for f in files:
        if f.endswith('%tpm.csv'):
            tpm_files.append(os.path.join(root, f))

print(f"找到 {len(tpm_files)} 个TPM预测文件: {[os.path.basename(f) for f in tpm_files]}")

if len(tpm_files) == 0:
    print("错误：未找到任何 *%tpm.csv 文件")
    exit(1)

# ==================== 3. 逐个合并 ====================
pred_cols = []  # 记录新增的预测列名

for tpm_file in tpm_files:
    filename = os.path.basename(tpm_file)
    pred = pd.read_csv(tpm_file)

    # 第一列是基因原始索引
    pred.rename(columns={pred.columns[0]: 'index'}, inplace=True)

    # 用模型文件名（去.csv）作为预测列名
    col_name = filename.replace('%tpm.csv', '')
    # 简化：用 model_type（parts[12]）作为短名
    parts = col_name.split('%')
    if len(parts) >= 13:
        short_name = f"pred_{parts[12]}"  # e.g. pred_C3D3, pred_C4D3
    else:
        short_name = f"pred_{len(pred_cols)}"

    # 处理重名
    base_name = short_name
    counter = 1
    while short_name in data.columns:
        short_name = f"{base_name}_{counter}"
        counter += 1

    pred.rename(columns={pred.columns[1]: short_name}, inplace=True)

    data = data.merge(pred, left_on='index_main', right_on='index', how='left')
    data.drop(columns=['index'], inplace=True)  # 合并后删掉重复的索引列
    pred_cols.append(short_name)
    print(f"  已合并: {filename} → {short_name}")

# ==================== 4. 整理列顺序：元数据在前，预测列在后 ====================
meta_cols = [c for c in data.columns if c not in pred_cols]
data = data[meta_cols + pred_cols]

# ==================== 5. 保存 ====================
data.to_csv(OUTPUT_FILE, index=False)
print(f"\n合并完成！")
print(f"  文件: {OUTPUT_FILE}")
print(f"  行数: {data.shape[0]}, 列数: {data.shape[1]}")
print(f"  元数据列 (0~{len(meta_cols)-1}): ...")
print(f"  预测列 ({len(meta_cols)}~{len(meta_cols)+len(pred_cols)-1}):")
for i, col in enumerate(pred_cols):
    print(f"    [{len(meta_cols)+i}] {col}")

# ==================== 6. 给 make_ensemble_model.py 的提示 ====================
print(f"\n======================================")
print(f"在 make_ensemble_model.py 中需要修改:")
print(f"  预测列索引: data.iloc[:, {len(meta_cols)}:{len(meta_cols)+len(pred_cols)}]")
print(f"======================================")
