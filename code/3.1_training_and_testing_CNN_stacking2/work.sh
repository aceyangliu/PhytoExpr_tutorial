# training
sbatch --gpus=1 1.Run_deep_learning.sh
# 使用模型预测所有数据
sbatch --gpus=1 2.Run_make_prediction.sh
# 合并预测结果
python 3.merge_predictions.py
# 集成多个CNN
python make_ensemble_model.py 0 .

# 统计
python 4.evaluate_ensemble.py
