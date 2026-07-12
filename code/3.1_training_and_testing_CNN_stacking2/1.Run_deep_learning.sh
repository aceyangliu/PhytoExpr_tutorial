#!/bin/bash

start=`date +%s`

# -----------------------------------------------------
echo "Loading ENV ..."
CONDA_BASE=$(conda info --base)
source ${CONDA_BASE}/etc/profile.d/conda.sh
conda activate pnas

module load cuda/11.8
module load cudnn/8.9.6.50_cuda11

# ========== 新增：自动配置XLA的CUDA数据目录 ==========
if [ -n "$CUDA_HOME" ]; then
    # 多数集群module会设置CUDA_HOME变量，直接使用
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
elif command -v nvcc &> /dev/null; then
    # 兜底：通过nvcc路径反向推导CUDA根目录
    CUDA_PATH=$(dirname $(dirname $(which nvcc)))
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_PATH"
else
    echo "Warning: CUDA path not detected, XLA may fail to find libdevice"
fi
# =====================================================

# -----------------------------------------------------
file=command_file_gpu0

count=0
while IFS= read -r command; do
    # 跳过空行或以#号开头的行
    [[ -z $command || $command =~ ^# ]] && continue
    count=$((count + 1))
    echo "Running task $count ..."
    eval "$command"
done < "$file"


# -----------------------------------------------------
end=`date +%s`
runtime=$((end-start))
h=$(($runtime/3600))
hh=$(($runtime%3600))
m=$(($hh/60))
s=$(($hh%60))

echo "Start= $start"
echo "End= $end"
echo "Run time= $h:$m:$s"
echo "Done!"

# ----------------------------------------------------
##module load miniforge3/24.11-env
##source activate py38
##xxx.py

##提交作业：sbatch --gpus=卡数 ./run.sh
##查看作业情况：squeue
##结束作业：scancel 作业号
##查看节点空闲情况：sinfo -p gpu

