# -*- coding: utf-8 -*-
"""
Plot training curves for the Transformer multi-task model.
Extracts per-epoch metrics from slurm-1124055.out.
"""

import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ============================================
# 1. Extract metrics from slurm output
# ============================================
with open('slurm-1124055.out', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Match the final step of each epoch (6692/6692)
# Line format:
#   6692/6692 [====] - 1204s ... - loss: 0.5623 - tpm_output_loss: 0.2845
#     - species_output_loss: 0.9262 - tpm_output_mse: 0.2845
#     - species_output_accuracy: 0.6544 - val_loss: 0.3771
#     - val_tpm_output_loss: 0.2353 - val_species_output_loss: 0.4726
#     - val_tpm_output_mse: 0.2353 - val_species_output_accuracy: 0.8196
pattern = (
    r'6692/6692\s*\[.*?\]\s*-\s*(\d+)s\s.*?'
    r'loss:\s*([\d.]+)\s*-\s*'
    r'tpm_output_loss:\s*([\d.]+)\s*-\s*'
    r'species_output_loss:\s*([\d.]+)\s*-\s*'
    r'tpm_output_mse:\s*([\d.]+)\s*-\s*'
    r'species_output_accuracy:\s*([\d.]+)\s*-\s*'
    r'val_loss:\s*([\d.]+)\s*-\s*'
    r'val_tpm_output_loss:\s*([\d.]+)\s*-\s*'
    r'val_species_output_loss:\s*([\d.]+)\s*-\s*'
    r'val_tpm_output_mse:\s*([\d.]+)\s*-\s*'
    r'val_species_output_accuracy:\s*([\d.]+)'
)

matches = re.findall(pattern, content)

if not matches:
    # Fallback: without time (no leading seconds)
    pattern2 = (
        r'6692/6692\s*\[.*?\].*?'
        r'loss:\s*([\d.]+)\s*-\s*'
        r'tpm_output_loss:\s*([\d.]+)\s*-\s*'
        r'species_output_loss:\s*([\d.]+)\s*-\s*'
        r'tpm_output_mse:\s*([\d.]+)\s*-\s*'
        r'species_output_accuracy:\s*([\d.]+)\s*-\s*'
        r'val_loss:\s*([\d.]+)\s*-\s*'
        r'val_tpm_output_loss:\s*([\d.]+)\s*-\s*'
        r'val_species_output_loss:\s*([\d.]+)\s*-\s*'
        r'val_tpm_output_mse:\s*([\d.]+)\s*-\s*'
        r'val_species_output_accuracy:\s*([\d.]+)'
    )
    matches = re.findall(pattern2, content)
    epoch_times = [None] * len(matches)
else:
    epoch_times = [int(m[0]) for m in matches]

print(f"Found {len(matches)} epochs with complete metrics")

# Columns (shift by 1 if time included):
# time_sec(opt), loss, tpm_output_loss, species_output_loss,
# tpm_output_mse, species_output_accuracy,
# val_loss, val_tpm_output_loss, val_species_output_loss,
# val_tpm_output_mse, val_species_output_accuracy

has_time = len(matches[0]) == 11

if has_time:
    train_loss        = np.array([float(m[1]) for m in matches])
    val_loss          = np.array([float(m[6]) for m in matches])
    train_tpm_mse     = np.array([float(m[4]) for m in matches])
    val_tpm_mse       = np.array([float(m[9]) for m in matches])
    train_species_acc = np.array([float(m[5]) for m in matches])
    val_species_acc   = np.array([float(m[10]) for m in matches])
else:
    train_loss        = np.array([float(m[0]) for m in matches])
    val_loss          = np.array([float(m[5]) for m in matches])
    train_tpm_mse     = np.array([float(m[3]) for m in matches])
    val_tpm_mse       = np.array([float(m[8]) for m in matches])
    train_species_acc = np.array([float(m[4]) for m in matches])
    val_species_acc   = np.array([float(m[9]) for m in matches])

epochs = np.arange(1, len(matches) + 1)

best_epoch = np.argmin(val_loss) + 1
best_val_loss = val_loss[best_epoch - 1]

# ============================================
# 2. Plot
# ============================================
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    f'Transformer Multi-Task Training Progress\n'
    f'(Best: Epoch {best_epoch}, val_loss={best_val_loss:.4f}, '
    f'val_species_acc={val_species_acc[best_epoch-1]*100:.1f}%)',
    fontsize=14, fontweight='bold'
)

# ---- (a) Total Loss ----
ax = axes[0, 0]
ax.plot(epochs, train_loss, 'o-', color='#2196F3', lw=2, ms=8, label='Train Loss')
ax.plot(epochs, val_loss, 's--', color='#FF5722', lw=2, ms=8, label='Val Loss')
ax.axvline(x=best_epoch, color='gray', ls=':', lw=1.2, alpha=0.7)
ax.annotate(f'Best epoch={best_epoch}\nval_loss={best_val_loss:.4f}',
            xy=(best_epoch, best_val_loss),
            xytext=(best_epoch + 0.35, best_val_loss + 0.015),
            fontsize=9, color='#FF5722',
            arrowprops=dict(arrowstyle='->', color='#FF5722', lw=1.2))
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('(a) Total Loss')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_xticks(epochs)

# ---- (b) TPM MSE ----
ax = axes[0, 1]
ax.plot(epochs, train_tpm_mse, 'o-', color='#4CAF50', lw=2, ms=8, label='Train TPM MSE')
ax.plot(epochs, val_tpm_mse, 's--', color='#FF9800', lw=2, ms=8, label='Val TPM MSE')
ax.axvline(x=best_epoch, color='gray', ls=':', lw=1.2, alpha=0.7)
ax.set_xlabel('Epoch')
ax.set_ylabel('MSE (log10 scale)')
ax.set_title('(b) TPM Regression MSE')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_xticks(epochs)

# ---- (c) Species Accuracy ----
ax = axes[1, 0]
ax.plot(epochs, train_species_acc * 100, 'o-', color='#9C27B0', lw=2, ms=8,
        label='Train Species Acc')
ax.plot(epochs, val_species_acc * 100, 's--', color='#E91E63', lw=2, ms=8,
        label='Val Species Acc')
ax.axhline(y=100/17, color='gray', ls=':', lw=1, alpha=0.5)
ax.annotate('Random (1/17 = 5.9%)', xy=(1.3, 100/17 + 2.5), fontsize=8, color='gray')
ax.axvline(x=best_epoch, color='gray', ls=':', lw=1.2, alpha=0.7)
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy (%)')
ax.set_title('(c) Species Classification Accuracy')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_xticks(epochs)
ax.set_ylim(0, 100)

# ---- (d) Overfitting Gap ----
ax = axes[1, 1]
gap_loss = val_loss - train_loss
gap_tpm  = val_tpm_mse - train_tpm_mse
gap_acc  = (train_species_acc - val_species_acc) * 100  # positive = overfit

x = np.arange(len(epochs))
width = 0.25
bars1 = ax.bar(x - width, gap_loss, width, color='#2196F3', alpha=0.85,
               label='Loss gap (val − train)')
bars2 = ax.bar(x, gap_tpm, width, color='#4CAF50', alpha=0.85,
               label='TPM MSE gap (val − train)')
bars3 = ax.bar(x + width, gap_acc, width, color='#E91E63', alpha=0.85,
               label='Species Acc gap (train − val)')

for bar in bars1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., h + 0.002, f'{h:.3f}',
            ha='center', va='bottom' if h >= 0 else 'top', fontsize=7, color='#2196F3')
for bar in bars2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., h + 0.002, f'{h:.3f}',
            ha='center', va='bottom' if h >= 0 else 'top', fontsize=7, color='#4CAF50')
for bar in bars3:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., h + 0.05, f'{h:.1f}%',
            ha='center', va='bottom' if h >= 0 else 'top', fontsize=7, color='#E91E63')

ax.axhline(y=0, color='black', lw=0.8)
ax.set_xlabel('Epoch')
ax.set_ylabel('Gap value')
ax.set_title('(d) Overfitting Analysis (Train − Val gap)')
ax.legend(loc='upper left', fontsize=8)
ax.grid(True, alpha=0.2, axis='y')
ax.set_xticks(x)
ax.set_xticklabels(epochs)

plt.tight_layout()
plt.savefig('training_process.png', dpi=150)
print("Saved: training_process.png")

# ============================================
# 3. Epoch training time
# ============================================
if has_time and epoch_times:
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    minutes = [t / 60 for t in epoch_times]
    ax2.bar(epochs, minutes, color='#607D8B', alpha=0.85, edgecolor='#37474F', width=0.6)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Time (minutes)')
    ax2.set_title('Training Time per Epoch')
    ax2.set_xticks(epochs)
    ax2.grid(True, alpha=0.3, axis='y')
    for i, t in enumerate(epoch_times):
        ax2.text(i + 1, minutes[i] + 0.2, f'{t//60}m {t%60}s',
                ha='center', fontsize=9)
    total_min = sum(epoch_times) / 60
    ax2.text(0.98, 0.92, f'Total: {total_min:.1f} min', transform=ax2.transAxes,
            ha='right', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
    plt.tight_layout()
    plt.savefig('epoch_times.png', dpi=150)
    print("Saved: epoch_times.png")

# ============================================
# 4. Print summary table
# ============================================
print("\n" + "=" * 95)
print(f"{'Epoch':<8} {'Train Loss':<11} {'Val Loss':<11} "
      f"{'Train Acc':<10} {'Val Acc':<10} "
      f"{'Train MSE':<10} {'Val MSE':<10} {'Time':<8}")
print("=" * 95)
for i in range(len(matches)):
    t_str = f"{epoch_times[i]//60}m{epoch_times[i]%60}s" if has_time else "N/A"
    print(f"Epoch {i+1:<3} {train_loss[i]:<11.4f} {val_loss[i]:<11.4f} "
          f"{train_species_acc[i]*100:<10.2f}% {val_species_acc[i]*100:<10.2f}% "
          f"{train_tpm_mse[i]:<10.4f} {val_tpm_mse[i]:<10.4f} {t_str:<8}")
print("=" * 95)
print(f"\n  Best epoch: {best_epoch} (lowest val_loss = {best_val_loss:.4f})")
print(f"  Final model metrics (from epoch {best_epoch}):")
print(f"    Species accuracy: {val_species_acc[best_epoch-1]*100:.2f}%")
print(f"    TPM MSE (log10):  {val_tpm_mse[best_epoch-1]:.4f}")
if best_epoch < len(matches):
    later_accs = val_species_acc[best_epoch:] * 100
    print(f"  EarlyStopping triggered: val_loss did not improve for 2 epochs after epoch {best_epoch}")
    print(f"    Epoch {best_epoch+1}+ validation accuracies: "
          + ", ".join([f"{a:.2f}%" for a in later_accs]))
