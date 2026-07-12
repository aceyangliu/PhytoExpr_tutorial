# 构建CNN堆叠集成模型
# 该脚本将27个不同的CNN子模型组合成一个集成模型，其中第一层是27个预训练的CNN，
# 第二层是一个线性回归模型（用于TPM预测）和一个平均层（用于物种分类）。
# 用于交叉验证的第fold折，通过命令行参数指定GPU设备和折数。

import pandas as pd
import numpy as np
import pickle
import keras.backend as K
from sklearn import linear_model
from sklearn.metrics import mean_squared_error
from keras.models import load_model
from keras.layers import *
from keras.models import Model
#from itertools import izip
from archi_conv import *  # 导入自定义CNN架构函数
from sys import argv
import os
import threading

# parameters
# ===================== 参数设置 =====================
os.environ["CUDA_VISIBLE_DEVICES"] = argv[1]  # 指定使用的GPU编号
#fold = int(argv[2])  # 交叉验证的当前折数（用于读取相应子模型和权重）
model_dir = argv[2]  # 两个.h5文件所在目录

# construct the full model
# ===================== 构建完整的集成模型图 =====================
# 输入层：形状为 (10000, 4) 的DNA序列one-hot编码（长度10000bp，4种碱基）
input = Input(shape=[10000,4])

# 通过剪裁层截取不同长度的输入片段，以适应不同感受野的卷积网络
# Cropping1D 表示从两端分别剪掉一定数量，如 Cropping1D(0) 保留全部10000bp
input4000 = Cropping1D(0)(input) # 4000 1000 1000 4000
input3000 = Cropping1D(1000)(input) # 3000 1000 1000 3000
input2000 = Cropping1D(2000)(input) # 2000 1000 1000 2000

# 依次构建27个不同的CNN架构，每个架构输出两个预测：TPM（表达量）和物种分类
# 每个build_CxDx函数的参数含义：输入张量，输出模式（'both'表示两个输出），
# 卷积层参数列表（卷积核数量、大小、padding、扩张率、dropout等），以及分类数等。
# 这些架构被命名为ARCHI01_ 到 ARCHI27_
# 以下27行构建所有子网络，结构相似，仅参数配置不同
x01a,x01b = build_C3D3(input3000,'both',[256,6,'valid',1,3,0.2,128,6,'valid',3,6,0.2,64,6,'valid',5,6,0.2,'NA','NA','NA','NA','NA','NA',128,0.1,64,0,128,0.1,64,0],17,'ARCHI01_')
#x02a,x02b = build_C4D3(input2000,'both',[256,3,'valid',1,3,0.2,128,6,'valid',1,6,0.2,128,3,'valid',3,6,0.2,32,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI02_')
#x03a,x03b = build_C4D3(input3000,'both',[256,6,'valid',1,3,0.2,128,3,'valid',5,6,0.2,128,6,'same',3,6,0.2,64,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI03_')
#x04a,x04b = build_C4D3(input3000,'both',[256,3,'valid',1,3,0.2,128,3,'valid',1,6,0.2,128,6,'valid',2,6,0.2,64,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI04_')
#x05a,x05b = build_C4D3(input3000,'both',[256,3,'valid',1,3,0.2,128,3,'valid',5,6,0.2,64,3,'same',3,6,0.2,64,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI05_')
#x06a,x06b = build_C4D2(input3000,'both',[256,6,'valid',1,6,0.2,128,3,'valid',5,6,0.2,128,6,'same',3,6,0.2,64,3,'valid',1,3,0.2,64,0.1,'NA','NA',64,0.1,'NA','NA'],17,'ARCHI06_')
#x07a,x07b = build_C4D3(input3000,'both',[256,3,'valid',1,3,0.2,128,3,'valid',2,6,0.2,64,3,'valid',3,6,0.2,64,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI07_')
#x08a,x08b = build_C4D3(input2000,'both',[256,3,'valid',1,3,0.2,128,3,'valid',2,6,0.2,128,3,'valid',3,6,0.2,32,6,'same',1,3,0.2,128,0.2,64,0,128,0.1,64,0],17,'ARCHI08_')
#x09a,x09b = build_C4D3(input2000,'both',[256,3,'valid',1,3,0.2,128,3,'same',1,6,0.2,64,3,'valid',2,6,0.2,32,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI09_')
#x10a,x10b = build_C4D3(input3000,'both',[256,6,'valid',1,6,0.2,128,3,'valid',5,6,0.2,128,6,'same',5,6,0.2,64,3,'same',5,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI10_')
#x11a,x11b = build_C3D3(input2000,'both',[256,3,'valid',1,6,0.2,128,3,'valid',1,3,0.2,64,3,'valid',1,3,0.2,'NA','NA','NA','NA','NA','NA',128,0.1,64,0,128,0.1,64,0],17,'ARCHI11_')
#x12a,x12b = build_C3D3(input2000,'both',[256,3,'valid',1,6,0.2,128,6,'valid',1,6,0.2,64,3,'same',1,6,0.2,'NA','NA','NA','NA','NA','NA',128,0.1,64,0,128,0.1,64,0],17,'ARCHI12_')
#x13a,x13b = build_C4D3(input2000,'both',[256,3,'valid',1,3,0.2,128,3,'valid',2,6,0.5,64,3,'valid',2,6,0.5,32,3,'same',1,6,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI13_')
#x14a,x14b = build_C4D3(input2000,'both',[256,3,'valid',1,3,0.2,128,6,'same',2,6,0.2,64,3,'valid',3,6,0.2,64,3,'same',1,6,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI14_')
#x15a,x15b = build_C4D2(input2000,'both',[256,3,'valid',1,3,0.2,128,6,'valid',2,6,0.2,128,3,'valid',3,6,0.2,64,3,'same',1,6,0.2,64,0.1,'NA','NA',64,0.1,'NA','NA'],17,'ARCHI15_')
#x16a,x16b = build_C4D3(input3000,'both',[256,6,'same',1,6,0.2,128,3,'valid',1,6,0.2,128,6,'valid',5,6,0.2,32,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI16_')
#x17a,x17b = build_C4D3(input4000,'both',[256,6,'valid',1,6,0.2,128,6,'valid',1,6,0.2,128,6,'same',3,6,0.2,64,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI17_')
x17a,x17b = build_C4D3(input3000,'both',[256,6,'valid',1,6,0.2,128,6,'valid',1,6,0.2,128,6,'same',3,6,0.2,64,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI17_')
#x18a,x18b = build_C3D2(input3000,'both',[256,6,'valid',1,3,0.2,128,6,'valid',3,3,0.2,64,3,'same',5,6,0.2,'NA','NA','NA','NA','NA','NA',64,0.1,'NA','NA',64,0.1,'NA','NA'],17,'ARCHI18_')
#x19a,x19b = build_C4D3(input3000,'both',[256,3,'valid',1,3,0.2,128,6,'valid',1,6,0.2,128,3,'valid',3,6,0.2,64,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI19_')
#x20a,x20b = build_C4D2(input3000,'both',[256,6,'valid',1,6,0.2,128,3,'valid',3,6,0.2,128,6,'same',1,6,0.2,32,6,'valid',1,6,0.2,64,0.1,'NA','NA',64,0.1,'NA','NA'],17,'ARCHI20_')
#x21a,x21b = build_C4D3(input3000,'both',[256,3,'valid',1,3,0.2,128,6,'same',1,6,0.2,128,3,'valid',3,6,0.2,32,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI21_')
#x22a,x22b = build_C4D2(input3000,'both',[256,6,'same',1,3,0.2,128,6,'same',1,6,0.2,64,6,'valid',5,6,0.2,64,6,'same',1,6,0.2,64,0.1,'NA','NA',64,0.1,'NA','NA'],17,'ARCHI22_')
#x23a,x23b = build_C4D3(input3000,'both',[256,3,'valid',1,3,0.2,128,6,'same',1,6,0.2,128,6,'valid',3,6,0.2,64,3,'same',1,6,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI23_')
#x24a,x24b = build_C4D3(input4000,'both',[256,3,'valid',1,3,0.2,128,6,'valid',1,6,0.2,128,6,'valid',1,6,0.2,32,3,'same',1,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI24_')
#x25a,x25b = build_C4D3(input4000,'both',[256,6,'valid',1,6,0.2,128,6,'valid',1,6,0.2,128,6,'same',3,6,0.2,64,3,'same',1,6,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI25_')
#x26a,x26b = build_C4D3(input4000,'both',[256,6,'valid',1,6,0.2,128,3,'valid',2,6,0.2,64,6,'same',3,6,0.2,64,3,'same',1,6,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI26_')
#x27a,x27b = build_C4D3(input4000,'both',[256,3,'valid',1,3,0.2,128,6,'valid',1,6,0.2,64,6,'valid',1,6,0.2,32,3,'same',5,3,0.2,128,0.1,64,0,128,0.1,64,0],17,'ARCHI27_')

# ---- 第二层模型（结合第一层输出） ----
# TPM预测：将27个CNN的TPM输出拼接，通过一个全连接层（线性回归）得到最终TPM预测
#xa=Concatenate()([x01a,x02a,x03a,x04a,x05a,x06a,x07a,x08a,x09a,x10a,x11a,x12a,x13a,x14a,x15a,x16a,x17a,x18a,x19a,x20a,x21a,x22a,x23a,x24a,x25a,x26a,x27a])
xa=Concatenate()([x01a,x17a])
xa=Dense(1,name='second_layer_model_tpm')(xa)  # 第二层TPM线性模型

# 物种分类：将27个CNN的物种预测进行平均，得到最终的物种概率
#xb=Average(name='second_layer_model_species')([x01b,x02b,x03b,x04b,x05b,x06b,x07b,x08b,x09b,x10b,x11b,x12b,x13b,x14b,x15b,x16b,x17b,x18b,x19b,x20b,x21b,x22b,x23b,x24b,x25b,x26b,x27b])
xb=Average(name='second_layer_model_species')([x01b,x17b])

# 构建完整的集成模型
ensemble_model = Model(inputs=input,outputs=[xa,xb])

# 为了后续加载第一层权重，从集成模型中提取27个子模型（子模型共享输入，输出各自的两个预测）
# 每个子模型通过层名称获取特定架构的输出，便于独立加载权重
submodel01 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI01_tpm_output').output,ensemble_model.get_layer('ARCHI01_species_output').output])
#submodel02 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI02_tpm_output').output,ensemble_model.get_layer('ARCHI02_species_output').output])
#submodel03 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI03_tpm_output').output,ensemble_model.get_layer('ARCHI03_species_output').output])
#submodel04 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI04_tpm_output').output,ensemble_model.get_layer('ARCHI04_species_output').output])
#submodel05 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI05_tpm_output').output,ensemble_model.get_layer('ARCHI05_species_output').output])
#submodel06 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI06_tpm_output').output,ensemble_model.get_layer('ARCHI06_species_output').output])
#submodel07 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI07_tpm_output').output,ensemble_model.get_layer('ARCHI07_species_output').output])
#submodel08 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI08_tpm_output').output,ensemble_model.get_layer('ARCHI08_species_output').output])
#submodel09 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI09_tpm_output').output,ensemble_model.get_layer('ARCHI09_species_output').output])
#submodel10 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI10_tpm_output').output,ensemble_model.get_layer('ARCHI10_species_output').output])
#submodel11 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI11_tpm_output').output,ensemble_model.get_layer('ARCHI11_species_output').output])
#submodel12 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI12_tpm_output').output,ensemble_model.get_layer('ARCHI12_species_output').output])
#submodel13 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI13_tpm_output').output,ensemble_model.get_layer('ARCHI13_species_output').output])
#submodel14 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI14_tpm_output').output,ensemble_model.get_layer('ARCHI14_species_output').output])
#submodel15 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI15_tpm_output').output,ensemble_model.get_layer('ARCHI15_species_output').output])
#submodel16 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI16_tpm_output').output,ensemble_model.get_layer('ARCHI16_species_output').output])
submodel17 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI17_tpm_output').output,ensemble_model.get_layer('ARCHI17_species_output').output])
#submodel18 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI18_tpm_output').output,ensemble_model.get_layer('ARCHI18_species_output').output])
#submodel19 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI19_tpm_output').output,ensemble_model.get_layer('ARCHI19_species_output').output])
#submodel20 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI20_tpm_output').output,ensemble_model.get_layer('ARCHI20_species_output').output])
#submodel21 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI21_tpm_output').output,ensemble_model.get_layer('ARCHI21_species_output').output])
#submodel22 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI22_tpm_output').output,ensemble_model.get_layer('ARCHI22_species_output').output])
#submodel23 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI23_tpm_output').output,ensemble_model.get_layer('ARCHI23_species_output').output])
#submodel24 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI24_tpm_output').output,ensemble_model.get_layer('ARCHI24_species_output').output])
#submodel25 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI25_tpm_output').output,ensemble_model.get_layer('ARCHI25_species_output').output])
#submodel26 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI26_tpm_output').output,ensemble_model.get_layer('ARCHI26_species_output').output])
#submodel27 = Model(inputs=ensemble_model.input,outputs=[ensemble_model.get_layer('ARCHI27_tpm_output').output,ensemble_model.get_layer('ARCHI27_species_output').output])

# 将所有子模型放入列表，按索引对应（索引0->ARCHI01, 26->ARCHI27）
#submodels = [submodel01,submodel02,submodel03,submodel04,submodel05,submodel06,submodel07,submodel08,submodel09,
#                      submodel10,submodel11,submodel12,submodel13,submodel14,submodel15,submodel16,submodel17,submodel18,
#                      submodel19,submodel20,submodel21,submodel22,submodel23,submodel24,submodel25,submodel26,submodel27]
submodels = [submodel01,submodel17]

##########################################################################################################
# Weights for the second-layer model
##########################################################################################################
##########################################################################################################
# 第二层模型的权重：线性回归模型
##########################################################################################################

# import data for the second-layer model
# 读取用于训练第二层模型的数据（包含27个CNN的预测TPM值及真实TPM中位数）
data = pd.read_csv('true_and_predicted_tpm.csv')
data.dropna(inplace=True)  # 去除缺失值

'''
def weights_for_the_second_layer_model(fold):
   # 根据指定的fold，使用除fold以外的样本训练线性回归模型，返回模型的权重（系数和截距）作为第二层TPM组合的权重。
   # 输入特征为27个CNN预测的TPM值（列索引动态计算），输出为真实TPM中位数。
   # 选取特征列：对于fold=1，特征列索引为 7 ~ 34 (0-based)？公式: (7+(fold-1)*28):(34+(fold-1)*28)
   # 注意数据中每一折的预测列可能占据28列（28个模型？，实际这里只有27个特征，但列范围可能包含额外列）
   #x_train = data.iloc[:,(7+(fold-1)*28):(34+(fold-1)*28)].loc[data['div1']!=fold,:]
   x_train = data.iloc[:,(7+(fold-1)*3):(9+(fold-1)*3)].loc[data['div1']!=fold,:]
   y_train = data.loc[data['div1']!=fold,'median']

   # 线性回归拟合
   model = linear_model.LinearRegression()
   model.fit(x_train,y_train)
   
   # 将权重和偏置扩展维度以匹配Keras层权重格式（(27,1)和(1,)）
   weights = [np.expand_dims(model.coef_,1),np.expand_dims(model.intercept_,1)]
   return weights
'''
# 改为（无fold，直接用全部数据训练第二层线性回归）
def weights_for_the_second_layer_model():
   # 预测列索引：merge_predictions.py 输出为 [10] pred_C3D3, [11] pred_C4D3
   x_train = data.iloc[:, 10:12]       # 2个模型的TPM预测值
   y_train = data['median']           # 真实TPM
   model = linear_model.LinearRegression()
   model.fit(x_train, y_train)
   weights = [np.expand_dims(model.coef_, 1),   # 形状 (2,1)
              np.expand_dims(model.intercept_, 0)]  # intercep_是标量，用axis=0 → (1,)
   return weights

'''
# 获取第二层模型的权重并设置到集成模型的对应全连接层
#weights = weights_for_the_second_layer_model(fold)
'''
# 改为
weights = weights_for_the_second_layer_model()

ensemble_model.get_layer('second_layer_model_tpm').set_weights(weights)
ensemble_model.get_layer('second_layer_model_tpm').trainable = False  # 冻结该层，不再训练

##########################################################################################################
# Weights for the first layer models
##########################################################################################################
##########################################################################################################
# 第一层模型的权重：27个预训练的CNN模型
##########################################################################################################

# get file names of first-layer models
'''
# 获取存放第一层模型的目录路径（根据fold不同）
model_path = 'ALL_BOTH_SEL/div1%'+str(fold)+'/'
model_files = os.listdir(model_path)
# 从文件名中提取架构名称（格式假设：...%ARCHIXX%...），并排序以确保与submodels顺序一致
# 按第13个%分割后的内容排序？原始代码可能有特定格式
archis = [x.split("%")[12] for x in model_files]
model_files = [x for _,x in sorted(zip(archis,model_files))]
print (model_files)  # 输出排序后的文件名列表，便于检查
'''
# 改为（直接从目录读取所有.h5文件，按文件名排序保证顺序一致）
model_files = sorted([f for f in os.listdir(model_dir) if f.endswith('.h5')])
print(model_files)

def get_weights_of_first_layer_model(path):
   model = load_model(path)
   weights = model.get_weights()
   del model  # 释放内存
   return weights

# transfer weights
# 将27个子模型的权重从预训练文件加载到集成模型的对应子模型中
#for model_index in range(27):
for model_index in range(2):
   print ('MODEL_INDEX: '+str(model_index))
   weights = get_weights_of_first_layer_model(model_dir+'/'+model_files[model_index])
   submodels[model_index].set_weights(weights)  # 设置权重
   submodels[model_index].trainable = False     # 冻结子模型，在后续使用中不更新

'''
# 保存完整的集成模型（包含冻结的第一层和第二层权重）
ensemble_model.save('EnsembleModel_AllSpecies_TPMSpecies_Fold'+str(fold)+'.h5')
'''
# 改为
ensemble_model.save('EnsembleModel_AllSpecies_TPMSpecies.h5')