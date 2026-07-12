# =============================================================================
# deep_learning_pro_ter.py
# 功能：使用启动子（promoter）和/或终止子（terminator）序列训练一个一维 CNN，
#      支持多种模型架构（C2D2~C4D3），并可进行多任务学习（TPM 回归 + 物种分类）。
# 输入：命令行参数（GPU编号、数据设置、超参数等），以及预处理好的数据集 data3.csv
# 输出：训练好的模型（.h5），并在 SUMMARY_FILE 中追加一行性能记录
# =============================================================================
# Hai Wang
import numpy as np
import pandas as pd
#from itertools import izip  # Python 2 的 itertools.izip，Python 3 中直接用 zip 即可
from keras.models import Model
from keras.layers import *
from keras.callbacks import EarlyStopping  # 早停机制
from keras.utils import to_categorical     # 将整数标签转换为 one-hot 编码
from sys import argv      # 读取命令行参数
import pickle             # 保存/加载预处理后的数据
import random
import os
import math
import threading          # 用于实现线程安全的数据生成器
from archi_conv import *  # 导入所有模型构建函数

# =============================================================================
# 1. 解析命令行参数
# =============================================================================
# parameters
species_all=['Ath','Bdi','Bvu','Cre','Csa','Gma','Mtr','Osa','Ppa','Ptr','Sbi','Sit','Sly','Stu','Svi','Vvi','Zma']
os.environ["CUDA_VISIBLE_DEVICES"] = argv[1]  # 指定使用哪张 GPU
species_and_method_used=argv[2]         # 'all' or 'species_only' or 'species_exclude'
predictor_type=argv[3]       # pro, ter, pro+ter
tpm_type=argv[4]             # 使用哪种 TPM 概括值：median, max, q95
div=argv[5]                  # 交叉验证的列名，div1, div2, div3, div4, div5
test_group=int(argv[6])      # 测试集的组号：1,2,3,4,5
upstream=int(argv[7])        # 启动子上游截取长度（bp）
downstream=int(argv[8])      # 启动子下游截取长度（bp）
batch_size_train=int(argv[9])  # 训练时的 batch size
batch_size_test=int(argv[10])  # 测试时的 batch size
task=argv[11]                  # 任务类型：both, tpm, species
# 如果做多任务学习，需要物种损失的权重
if task=='both':
   species_weight=float(argv[12])
else:
   species_weight=argv[12]
model_type=argv[13]   # 模型架构类型：C2D3, C3D3, C4D3, C2D2, C3D2, C4D2
parameters=argv[14:]  # 剩余的全部参数，传给模型构建函数（长度 24），按顺序传入，如卷积核数量、全连接层神经元数量等，具体含义见 archi_conv.py 中各函数定义

# =============================================================================
# 2. 加载预处理好的数据集
# =============================================================================
# 为了加速后续运行，第一次读取原始的 CSV 后会存成 pickle 文件，之后直接加载 pickle。

# load all data
# if data.pickle does not exist, load data and create pickle file
# else load pickle file

if os.path.exists('data3.pickle'):
   with open('data3.pickle','rb') as f:
      data=pickle.load(f)
elif os.path.exists('../../data/data3.csv'):
   data=pd.read_csv('../../data/data3.csv')
   with open('data3.pickle','wb') as f:
      pickle.dump(data,f)
else:
   data=pd.read_csv('data3.csv')
   with open('data3.pickle','wb') as f:
      pickle.dump(data,f)

# -----------------------------------------------------------------------------
# 2.1 根据命令行参数筛选物种
# -----------------------------------------------------------------------------
# filter data by species
if species_and_method_used!='all':
   species_used,method_used=species_and_method_used.split('_')
   # 注意：这里的筛选是针对整个数据集的，而不是针对训练/测试集分开筛选。
   # 也就是说，如果选择了 species_only，训练集和测试集中都会只保留该物种；
   # 如果选择了 species_exclude，训练集和测试集中都会去掉该物种。
   if method_used=='only':  # 只保留指定物种的数据
      data=data[data.species==species_used]
      species_all=[species_used]
   elif method_used=='exclude':  # 排除指定物种的数据
      data=data[data.species!=species_used]
      species_all.remove(species_used)
   else:
      print (f"Error: Wrong method")

# =============================================================================
# 3. 序列 one-hot 编码函数
# =============================================================================
# one-hot encoding
nts={'A':0,'C':1,'G':2,'T':3}

def one_hot_encoding(seq):
   one_hot_encoded=np.zeros(shape=(len(seq),4))
   for i,nt in enumerate(seq):
      one_hot_encoded[i,nts[nt]]=1
   return one_hot_encoded

# =============================================================================
# 4. 构建预测器（X）和目标（y）
# =============================================================================
# 从 data 表格中逐行读取启动子、终止子序列和表达量，同时根据分组信息划分训练/测试集
#########################################################################################
# build predictors and targets
#########################################################################################

species=[]     # 每个样本的物种缩写
predictors=[]  # DNA 序列（字符串）,根据 predictor_type 可能是启动子、终止子或两者拼接
targets=[]     # 表达量（log10(TPM+1)）
groups=[]      # 该样本在交叉验证中的组号

for spe, pro, ter, tpm, group in zip(data['species'], data['pro_seqs'], data['ter_seqs'], data[tpm_type], data[div]):
   # 仅保留启动子和终止子长度均为 10000 的个体（原始上游/下游各取了 5000 bp）
   if len(str(pro))==10000 and len(str(ter))==10000:
      # 从 10000 bp 的完整区域中截取指定的上下游片段
      pro=pro[(5000-upstream):(5000+downstream)]  # 启动子区域
      ter=ter[(5000-downstream):(5000+upstream)]  # 终止子区域
      # 只保留不含 'N' 的序列（确保序列质量）
      if ('N' not in pro) and ('N' not in ter): 
         species.append(spe)
         if predictor_type=='pro':
            predictors.append(pro)
         elif predictor_type=='ter':
            predictors.append(ter)
         elif predictor_type=='pro+ter':  # 直接将启动子和终止子拼接成一长序列
            predictors.append(pro+ter)
         targets.append(np.log10(tpm+1))  # 对数变换，使表达量分布更接近正态
         groups.append(group)

species=np.array(species)
predictors=np.array(predictors)
targets=np.array(targets)
groups=np.array(groups)

# -----------------------------------------------------------------------------
# 4.1 将物种标签转换为 one-hot 编码
# -----------------------------------------------------------------------------
# species to nums
species2num = dict([(x,i) for i,x in enumerate(species_all)])  # 物种名->整数
num2species = dict([(i,x) for i,x in enumerate(species_all)])
species_num=np.array([species2num[x] for x in species])
species_num=to_categorical(species_num,num_classes=len(species_all))  # one-hot

# -----------------------------------------------------------------------------
# 4.2 根据分组列划分训练集和测试集
# -----------------------------------------------------------------------------
# train/test splitting
train_indices=[i for i,x in enumerate(groups) if x!=test_group]
test_indices=[i for i,x in enumerate(groups) if x==test_group]
random.shuffle(train_indices)
random.shuffle(test_indices)

species_train=species_num[train_indices] # (451130, 17)
species_test=species_num[test_indices]   # (117199, 17)
predictors_train=predictors[train_indices]
predictors_test=predictors[test_indices]
targets_train=targets[train_indices]
targets_test=targets[test_indices]

# =============================================================================
# 5. 线程安全的数据生成器
# =============================================================================
# 因为 Keras 的 fit_generator 在多线程环境下可能遇到线程安全问题，
# 这里自定义了一个加锁的迭代器和装饰器。
# data generator
class threadsafe_iter:
    """给迭代器加锁，保证每次调用 next() 时不被其他线程干扰"""
    def __init__(self, it):
        self.it = it
        self.lock = threading.Lock()
    def __iter__(self):
        return self
    def __next__(self):
        with self.lock:
            return next(self.it)

def threadsafe_generator(f):
    """将一个生成器函数包装为线程安全的版本"""
    def g(*a, **kw):
        return threadsafe_iter(f(*a, **kw))
    return g

@threadsafe_generator
def data_generation(seqs,tpms,species,batch_size):
  """
    生成器：无限循环地按 batch 输出训练/测试数据
    根据任务类型返回：
        task='both'    -> 序列, {'tpm_output': tpms, 'species_output': species}
        task='tpm'     -> 序列, tpms
        task='species' -> 序列, species
  """
  while True:
   for i in range(int(np.ceil(len(seqs)/float(batch_size)))):  # 取出当前 batch 的索引范围
      if i==np.ceil(len(seqs)/float(batch_size))-1:            # 最后一个 batch，可能不满
         seqs_in_batch=seqs[(batch_size*i):]
         tpms_in_batch=tpms[(batch_size*i):]
         species_in_batch=species[(batch_size*i):]
      else:
         seqs_in_batch=seqs[(batch_size*i):(batch_size*(i+1))]
         tpms_in_batch=tpms[(batch_size*i):(batch_size*(i+1))]
         species_in_batch=species[(batch_size*i):(batch_size*(i+1))]
      seqs_in_batch=np.array([one_hot_encoding(x) for x in seqs_in_batch])  # 对 DNA 序列进行 one-hot 编码
      if task=='both':
         yield seqs_in_batch,{'tpm_output':tpms_in_batch,'species_output':species_in_batch}
      elif task=='tpm':
         yield seqs_in_batch,tpms_in_batch
      elif task=='species':
         yield seqs_in_batch,species_in_batch

# 创建训练和测试的数据生成器
training_generator=data_generation(predictors_train,targets_train,species_train,batch_size_train)
testing_generator=data_generation(predictors_test,targets_test,species_test,batch_size_test)

# =============================================================================
# 6. 构建模型
# =============================================================================
# 根据选择使用启动子、终止子还是两者拼接，确定输入序列的总长度
# build the model
if predictor_type=='pro+ter':
   input_length=2*(upstream+downstream)
else:
   input_length=upstream+downstream

# 模型输入：形状 (batch, input_length, 4)
input=Input(shape=(input_length,4))

# 根据 model_type 调用 archi_conv 中对应的构建函数
if model_type=='C2D2':
   x=build_C2D2(input,task,parameters,len(species_all))
elif model_type=='C3D2':
   x=build_C3D2(input,task,parameters,len(species_all))
elif model_type=='C4D2':
   x=build_C4D2(input,task,parameters,len(species_all))
elif model_type=='C2D3':
   x=build_C2D3(input,task,parameters,len(species_all))
elif model_type=='C3D3':
   x=build_C3D3(input,task,parameters,len(species_all))
elif model_type=='C4D3':
   x=build_C4D3(input,task,parameters,len(species_all))
else:
   print("Error: wrong model type.")

model=Model(inputs=input,outputs=x)
model.summary()

total_params = model.count_params()  # 总参数量
flatten_width = model.get_layer('flatten').output_shape[1]  # flatten 层宽度

# =============================================================================
# 7. 训练与评估
# =============================================================================
# 早停回调：如果连续 2 个 epoch 验证损失没有下降，则停止训练并恢复最佳权重
# training and testing
callbacks=[EarlyStopping(monitor='val_loss',patience=2,verbose=0,restore_best_weights=True)]

# ---------- 多任务训练（both） ----------
if task=='both':
   # # 定义两个输出的损失权重：TPM损失权重固定为1，物种损失权重由变量species_weight控制
   loss_weights={'tpm_output':1,'species_output':species_weight}
   
   # 编译模型，使用Adam优化器
   model.compile(optimizer='adam',
                 # 分别为两个输出指定损失函数：TPM用MSE，物种用分类交叉熵
                 loss={'tpm_output':'mean_squared_error','species_output':'categorical_crossentropy'},
                 # 传入上面定义的损失权重
                 loss_weights=loss_weights,
                 # 监控指标：TPM输出用MSE，物种输出用准确率
                 metrics={'tpm_output':'mse','species_output':'accuracy'})
   
   # 使用生成器进行训练，training_generator提供训练数据
   model.fit_generator(generator=training_generator,
                       # 每个epoch的步数 = 训练样本数 / 批次大小（向上取整）
                       steps_per_epoch=int(np.ceil(len(species_train)/float(batch_size_train))),
                       epochs=100,                # 训练100个epoch
                       callbacks=callbacks,       # 训练回调函数列表（如早停、模型保存等）
                       validation_data=testing_generator,  # 验证集数据生成器
                       validation_steps=int(np.ceil(len(species_test)/float(batch_size_test))),  # 验证步数 = 测试样本数 / 批次大小（向上取整）
                       max_queue_size=10,         # 数据生成器队列最大容量
                       workers=4,                 # 使用10个工作进程加载数据
                       use_multiprocessing=True)  # 启用多进程数据加载
   
   # 评估，使用测试集生成器
   val_loss, val_tpm_output_loss, val_species_output_loss, val_tpm_output_mse, \
   val_species_output_accuracy = model.evaluate_generator(generator=testing_generator,
                                                          # 评估步数，同上
                                                          steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                                          max_queue_size=10,         # 队列大小
                                                          workers=4,                 # 工作进程数
                                                          use_multiprocessing=True)  # 多进程加速
   
   # 以追加模式打开SUMMARY_FILE文件，用于记录结果
   with open('SUMMARY_FILE',"a+") as result_file:
      # 构建日志字符串：用百分号拼接命令行参数（去掉第二个参数）、总参数量、flatten层宽度、物种输出损失值（取前6个字符）、TPM输出MSE（前6个字符）、物种准确率（前6个字符）
      logtext="%".join(argv[:1]+argv[2:]+[str(total_params),str(flatten_width),str(val_species_output_loss)[:6],str(val_tpm_output_mse)[:6],str(val_species_output_accuracy)[:6]])
      result_file.write(logtext)  # 将日志写入文件
      result_file.write("\n")     # 写换行符，每条记录占一行

# ---------- 仅 TPM 回归任务 ----------
elif task=='tpm':
   model.compile(optimizer='adam',
                 loss='mean_squared_error',
                 metrics=['mse'])
   model.fit_generator(generator=training_generator,
                       steps_per_epoch=int(np.ceil(len(species_train)/float(batch_size_train))),
                       epochs=100,
                       callbacks=callbacks,
                       validation_data=testing_generator,
                       validation_steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                       max_queue_size=10,
                       workers=4,
                       use_multiprocessing=True)
   val_tpm_output_loss,val_tpm_output_mse = model.evaluate_generator(generator=testing_generator,
                                                                     steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                                                     max_queue_size=10,
                                                                     workers=4,
                                                                     use_multiprocessing=True)
   with open('SUMMARY_FILE',"a+") as result_file:
      logtext="%".join(argv[:1]+argv[2:]+[str(total_params),str(flatten_width),'NA',str(val_tpm_output_mse)[:6],'NA'])
      result_file.write(logtext)
      result_file.write("\n")

# ---------- 仅物种分类任务 ----------
elif task=='species':
   model.compile(optimizer='adam',
                 loss='categorical_crossentropy',
                 metrics=['accuracy'])
   model.fit_generator(generator=training_generator,
                       steps_per_epoch=int(np.ceil(len(species_train)/float(batch_size_train))),
                       epochs=100,
                       callbacks=callbacks,
                       validation_data=testing_generator,
                       validation_steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                       max_queue_size=10,
                       workers=4,
                       use_multiprocessing=True)
   val_species_output_loss,val_species_output_accuracy = model.evaluate_generator(generator=testing_generator,
                                                                                  steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                                                                  max_queue_size=10,
                                                                                  workers=4,
                                                                                  use_multiprocessing=True)
   with open('SUMMARY_FILE',"a+") as result_file:
      logtext="%".join(argv[:1]+argv[2:]+[str(total_params),str(flatten_width),str(val_species_output_loss)[:6],'NA',str(val_species_output_accuracy)[:6]])
      result_file.write(logtext)
      result_file.write("\n")

# 保存训练好的模型，文件名包含本次运行的关键信息
model.save(logtext+'.h5')


"""
predicted_tpm,predicted_species=model.predict_generator(generator=testing_generator,
                                                        steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                                        max_queue_size=50,
                                                        workers=20,
                                                        use_multiprocessing=False)

predicted_tpm=np.squeeze(predicted_tpm)
R=np.corrcoef(np.squeeze(predicted_tpm),targets_test)[0,1]

predicted_species=np.argmax(predicted_species,axis=1)
true_species=np.argmax(species_test,axis=1)
accuracy=np.sum(predicted_species == true_species)/float(len(true_species))
"""
