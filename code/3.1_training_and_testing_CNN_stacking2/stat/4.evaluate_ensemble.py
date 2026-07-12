# =============================================================================
# evaluate_ensemble.py
# 评估集成模型与单模型的 TPM 预测和物种分类性能，并绘图
#
# 输入：
#   true_and_predicted_tpm.csv     — 合并后的TPM预测 + 真实值
#   *%species.csv (×2)             — 两个模型的物种预测概率
#   data3.csv                      — 原始数据（获取真实物种标签）
#
# 输出：
#   evaluation_tpm.png             — TPM 预测评估图
#   evaluation_species.png         — 物种分类评估图
#   evaluation_report.txt          — 数值评估报告
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, accuracy_score
from scipy.stats import pearsonr, spearmanr
import os, glob, sys

# ===================== 配置 =====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

# 17 个物种缩写
SPECIES_ALL = ['Ath','Bdi','Bvu','Cre','Csa','Gma','Mtr','Osa',
               'Ppa','Ptr','Sbi','Sit','Sly','Stu','Svi','Vvi','Zma']

def main():
    print("=" * 60)
    print("集成模型评估")
    print("=" * 60)

    # ===================== 1. 加载数据 =====================
    # TPM 合并表
    tpm_file = 'true_and_predicted_tpm.csv'
    if not os.path.exists(tpm_file):
        print(f"错误：找不到 {tpm_file}")
        sys.exit(1)
    data = pd.read_csv(tpm_file)
    print(f"\n[1] 加载 {tpm_file}: {data.shape[0]} 行, {data.shape[1]} 列")
    print(f"    列名: {list(data.columns)}")

    # 去除缺失值
    data = data.dropna(subset=['median', 'pred_C3D3', 'pred_C4D3'])
    print(f"    去除缺失值后: {data.shape[0]} 行")

    # 真实 TPM (log10 空间) 和 原始空间
    y_true_log = data['median'].values
    # median 已经是 log10(x+1) 变换后的值，逆变换回原始 TPM
    y_true_tpm = 10**y_true_log - 1

    # 两个模型的预测 (log10 空间)
    pred1_log = data['pred_C3D3'].values   # C3D3
    pred2_log = data['pred_C4D3'].values   # C4D3

    # ===================== 2. 训练集成第二层 =====================
    print("\n[2] 训练集成第二层（线性回归）...")
    X_train = np.column_stack([pred1_log, pred2_log])
    lr = LinearRegression()
    lr.fit(X_train, y_true_log)
    w1, w2 = lr.coef_
    bias = lr.intercept_
    print(f"    权重: w1(C3D3)={w1:.4f}, w2(C4D3)={w2:.4f}, bias={bias:.4f}")

    # 集成预测
    ensemble_log = lr.predict(X_train)

    # ===================== 3. TPM 评估指标 =====================
    print("\n[3] TPM 预测评估 (log10 空间) ...")
    tpm_results = {}
    for name, pred in [('C3D3', pred1_log), ('C4D3', pred2_log), ('Ensemble', ensemble_log)]:
        mse = mean_squared_error(y_true_log, pred)
        pr, pp = pearsonr(y_true_log, pred)
        sr, sp = spearmanr(y_true_log, pred)
        mae = np.mean(np.abs(y_true_log - pred))
        tpm_results[name] = {'MSE': mse, 'Pearson R': pr, 'Spearman R': sr, 'MAE': mae}
        print(f"    {name:10s}: MSE={mse:.6f}, Pearson R={pr:.4f}, Spearman R={sr:.4f}, MAE={mae:.6f}")

    # ===================== 4. 物种分类评估 =====================
    print("\n[4] 物种分类评估 ...")

    # 加载物种预测 CSV
    species_files = sorted(glob.glob('*%species.csv'))
    if len(species_files) < 2:
        print(f"    警告：只找到 {len(species_files)} 个物种预测文件")

    species_preds = {}
    species_labels = {
        'C3D3': 'C3D3',   # 默认标签，后面会根据文件名更新
        'C4D3': 'C4D3'
    }

    # 找到 C3D3 和 C4D3 对应的文件
    c3d3_file = [f for f in species_files if 'C3D3' in f]
    c4d3_file = [f for f in species_files if 'C4D3' in f]

    sp_prob1 = None  # C3D3 的物种概率
    sp_prob2 = None  # C4D3 的物种概率

    if c3d3_file:
        sp1 = pd.read_csv(c3d3_file[0])
        # 第一列是基因索引，剩余17列是各物种概率
        sp1_index = sp1.iloc[:, 0].values
        sp_prob1 = sp1.iloc[:, 1:18].values
        print(f"    C3D3 物种预测: {sp1.shape[0]} 行, {sp1.shape[1]} 列")
        print(f"    物种列: {list(sp1.columns[1:18])}")

    if c4d3_file:
        sp2 = pd.read_csv(c4d3_file[0])
        sp2_index = sp2.iloc[:, 0].values
        sp_prob2 = sp2.iloc[:, 1:18].values
        print(f"    C4D3 物种预测: {sp2.shape[0]} 行, {sp2.shape[1]} 列")

    # 获取真实物种标签（从 TPM 合并表或 data3.csv）
    if 'species' in data.columns:
        true_species = data['species'].values
    else:
        # 从 data3.csv 读取
        data3 = pd.read_csv('../../data/data3.csv')
        true_species = data3['species'].values

    # 对齐索引：物种预测的 index 对应 data 的 index_main
    # 需要确保 pred 和 true 对齐
    # species CSV 的第一列是基因在 data3 中的原始索引
    if sp_prob1 is not None and sp_prob2 is not None:
        # 获取两个物种预测中共有的基因索引
        common_idx = np.intersect1d(sp1_index, sp2_index)
        # 进一步与 TPM 数据的 index_main 对齐
        common_idx = np.intersect1d(common_idx, data['index_main'].values)
        print(f"    共有基因数: {len(common_idx)}")

        # 提取对应位置的预测和标签
        mask1 = np.isin(sp1_index, common_idx)
        mask2 = np.isin(sp2_index, common_idx)
        mask_data = data['index_main'].isin(common_idx)

        sp1_aligned = sp_prob1[mask1]
        sp2_aligned = sp_prob2[mask2]

        # 按 index_main 排序确保对齐
        sort1 = np.argsort(sp1_index[mask1])
        sort2 = np.argsort(sp2_index[mask2])
        sort_data = np.argsort(data['index_main'].values[mask_data])

        sp1_aligned = sp1_aligned[sort1]
        sp2_aligned = sp2_aligned[sort2]
        true_sp_aligned = true_species[mask_data][sort_data]

        # 单模型预测（argmax）
        pred_sp1 = np.argmax(sp1_aligned, axis=1)
        pred_sp2 = np.argmax(sp2_aligned, axis=1)

        # 集成预测：平均概率 → argmax
        sp_ensemble = (sp1_aligned + sp2_aligned) / 2.0
        pred_sp_ensemble = np.argmax(sp_ensemble, axis=1)

        # 真实物种转换为数字标签
        species_to_idx = {s: i for i, s in enumerate(SPECIES_ALL)}
        true_sp_numeric = np.array([species_to_idx.get(s, -1) for s in true_sp_aligned])
        valid = true_sp_numeric >= 0
        true_sp_numeric = true_sp_numeric[valid]
        pred_sp1 = pred_sp1[valid]
        pred_sp2 = pred_sp2[valid]
        pred_sp_ensemble = pred_sp_ensemble[valid]

        # 计算准确率
        species_results = {}
        for name, pred in [('C3D3', pred_sp1), ('C4D3', pred_sp2), ('Ensemble', pred_sp_ensemble)]:
            acc = accuracy_score(true_sp_numeric, pred)
            species_results[name] = acc
            print(f"    {name:10s}: Accuracy = {acc:.4f} ({acc*100:.2f}%)")

        # 每物种准确率
        print("\n    各物种准确率:")
        species_per_class = {}
        for name, pred in [('C3D3', pred_sp1), ('C4D3', pred_sp2), ('Ensemble', pred_sp_ensemble)]:
            per_class = {}
            for i, sp_name in enumerate(SPECIES_ALL):
                mask_sp = true_sp_numeric == i
                if mask_sp.sum() > 0:
                    per_class[sp_name] = accuracy_score(true_sp_numeric[mask_sp], pred[mask_sp])
            species_per_class[name] = per_class
            avg = np.mean(list(per_class.values()))
            print(f"    {name}: 平均={avg:.4f}")

        # 打印每物种表格
        print(f"\n    {'Species':<6}", end='')
        for sp in SPECIES_ALL:
            print(f"{sp:<6}", end='')
        print()
        for name in ['C3D3', 'C4D3', 'Ensemble']:
            print(f"    {name:<6}", end='')
            for sp in SPECIES_ALL:
                acc = species_per_class[name].get(sp, np.nan)
                if np.isnan(acc):
                    print(f"{'NA':<6}", end='')
                else:
                    print(f"{acc:<6.3f}", end='')
            print()

    # ===================== 5. 保存数值报告 =====================
    print("\n[5] 保存评估报告 ...")
    with open('evaluation_report.txt', 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("集成模型评估报告\n")
        f.write("=" * 60 + "\n\n")

        f.write("--- 第二层线性回归权重 ---\n")
        f.write(f"w1 (C3D3) = {w1:.6f}\n")
        f.write(f"w2 (C4D3) = {w2:.6f}\n")
        f.write(f"bias      = {bias:.6f}\n")
        f.write(f"公式: ensemble = {w1:.4f} * pred_C3D3 + {w2:.4f} * pred_C4D3 + {bias:.4f}\n\n")

        f.write("--- TPM 预测性能 (log10 空间) ---\n")
        f.write(f"{'Model':<12} {'MSE':>10} {'Pearson R':>10} {'Spearman R':>10} {'MAE':>10}\n")
        for name, metrics in tpm_results.items():
            f.write(f"{name:<12} {metrics['MSE']:>10.6f} {metrics['Pearson R']:>10.4f} {metrics['Spearman R']:>10.4f} {metrics['MAE']:>10.6f}\n")

        if sp_prob1 is not None and sp_prob2 is not None:
            f.write("\n--- 物种分类准确率 ---\n")
            for name, acc in species_results.items():
                f.write(f"{name:<12} {acc:.4f} ({acc*100:.2f}%)\n")

            f.write("\n--- 各物种准确率 ---\n")
            f.write(f"{'Species':<8}")
            for sp in SPECIES_ALL:
                f.write(f"{sp:>6}")
            f.write("\n")
            for name in ['C3D3', 'C4D3', 'Ensemble']:
                f.write(f"{name:<8}")
                for sp in SPECIES_ALL:
                    acc = species_per_class[name].get(sp, np.nan)
                    if np.isnan(acc):
                        f.write(f"{'NA':>6}")
                    else:
                        f.write(f"{acc:>6.3f}")
                f.write("\n")

    print("    已保存: evaluation_report.txt")

    # ===================== 6. 绘图 =====================
    print("\n[6] 生成图表 ...")

    # ---- 图1: TPM 评估 ----
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

    # 颜色方案
    colors = {'C3D3': '#E74C3C', 'C4D3': '#3498DB', 'Ensemble': '#2ECC71'}

    # 子图1-3: 散点图 (True vs Predicted)
    for idx, (name, pred) in enumerate([('C3D3', pred1_log), ('C4D3', pred2_log), ('Ensemble', ensemble_log)]):
        ax = fig.add_subplot(gs[0, idx])
        # 采样以提高绘图速度
        n_sample = min(20000, len(y_true_log))
        sample_idx = np.random.choice(len(y_true_log), n_sample, replace=False)
        ax.scatter(y_true_log[sample_idx], pred[sample_idx],
                   c=colors[name], alpha=0.15, s=3, edgecolors='none')
        ax.plot([y_true_log.min(), y_true_log.max()],
                [y_true_log.min(), y_true_log.max()], 'k--', linewidth=0.8, alpha=0.5)
        ax.set_xlabel('True TPM (log10)', fontsize=11)
        ax.set_ylabel('Predicted TPM (log10)', fontsize=11)
        pr_val = tpm_results[name]['Pearson R']
        mse_val = tpm_results[name]['MSE']
        ax.set_title(f'{name}\nPearson R={pr_val:.4f}  MSE={mse_val:.4f}', fontsize=12)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    # 子图4: MSE 柱状图
    ax4 = fig.add_subplot(gs[1, 0])
    models = list(tpm_results.keys())
    mse_vals = [tpm_results[m]['MSE'] for m in models]
    bars = ax4.bar(models, mse_vals, color=[colors[m] for m in models], edgecolor='white')
    ax4.set_ylabel('MSE', fontsize=11)
    ax4.set_title('TPM Prediction — MSE (lower is better)', fontsize=12)
    for bar, val in zip(bars, mse_vals):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mse_vals)*0.01,
                 f'{val:.4f}', ha='center', fontsize=10, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)

    # 子图5: Pearson R 柱状图
    ax5 = fig.add_subplot(gs[1, 1])
    pr_vals = [tpm_results[m]['Pearson R'] for m in models]
    bars = ax5.bar(models, pr_vals, color=[colors[m] for m in models], edgecolor='white')
    ax5.set_ylabel('Pearson R', fontsize=11)
    ax5.set_title('TPM Prediction — Pearson R (higher is better)', fontsize=12)
    ax5.set_ylim(min(pr_vals)*0.99, max(pr_vals)*1.005)
    for bar, val in zip(bars, pr_vals):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f'{val:.4f}', ha='center', fontsize=10, fontweight='bold')
    ax5.grid(axis='y', alpha=0.3)

    # 子图6: 残差分布
    ax6 = fig.add_subplot(gs[1, 2])
    for name, pred in [('C3D3', pred1_log), ('C4D3', pred2_log), ('Ensemble', ensemble_log)]:
        residuals = y_true_log - pred
        ax6.hist(residuals, bins=80, alpha=0.4, color=colors[name], label=name, density=True)
    ax6.set_xlabel('Residual (True - Predicted)', fontsize=11)
    ax6.set_ylabel('Density', fontsize=11)
    ax6.set_title('Residual Distribution', fontsize=12)
    ax6.legend(fontsize=9)
    ax6.grid(axis='y', alpha=0.3)

    fig.suptitle('Ensemble Model Evaluation — TPM Prediction', fontsize=14, fontweight='bold', y=1.01)
    fig.savefig('evaluation_tpm.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("    已保存: evaluation_tpm.png")

    # ---- 图2: 物种分类评估 ----
    if sp_prob1 is not None and sp_prob2 is not None:
        fig2, axes = plt.subplots(1, 2, figsize=(16, 6))

        # 子图1: 总体准确率对比
        ax1 = axes[0]
        sp_models = list(species_results.keys())
        sp_accs = [species_results[m] for m in sp_models]
        bars = ax1.bar(sp_models, sp_accs, color=[colors[m] for m in sp_models], edgecolor='white')
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.set_title('Species Classification — Overall Accuracy', fontsize=13)
        ax1.set_ylim(0, max(sp_accs)*1.15)
        for bar, val in zip(bars, sp_accs):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f'{val:.3f}', ha='center', fontsize=11, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)

        # 子图2: 每物种准确率热力图风格
        ax2 = axes[1]
        n_species = len(SPECIES_ALL)
        x = np.arange(n_species)
        width = 0.25
        for i, name in enumerate(['C3D3', 'C4D3', 'Ensemble']):
            accs = [species_per_class[name].get(sp, 0) for sp in SPECIES_ALL]
            ax2.bar(x + i*width, accs, width, color=colors[name], edgecolor='white', label=name)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('Species Classification — Per-Species Accuracy', fontsize=13)
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(SPECIES_ALL, fontsize=9)
        ax2.legend(fontsize=10)
        ax2.set_ylim(0, 1.0)
        ax2.grid(axis='y', alpha=0.3)

        fig2.suptitle('Ensemble Model Evaluation — Species Classification', fontsize=14, fontweight='bold', y=1.01)
        fig2.savefig('evaluation_species.png', dpi=150, bbox_inches='tight')
        plt.close(fig2)
        print("    已保存: evaluation_species.png")

    # ===================== 7. 总结 =====================
    print("\n" + "=" * 60)
    print("评估完成！生成文件：")
    print("  evaluation_tpm.png      — TPM 回归评估图")
    if sp_prob1 is not None:
        print("  evaluation_species.png  — 物种分类评估图")
    print("  evaluation_report.txt   — 数值评估报告")
    print("=" * 60)

if __name__ == '__main__':
    main()
