# 使用已训练好的CNN模型对DNA序列进行预测。
# 根据指定的目录、上下游长度，对存储的启动子-终止子序列进行TPM和物种分类预测，
# 并将结果保存为CSV文件。
# 通过命令行参数指定GPU设备、模型目录、上游长度和下游长度。

# Hai Wang
import numpy as np
import pandas as pd
#from itertools import izip
from keras.utils import to_categorical
from keras.models import load_model
from sys import argv
import keras.backend as K
import pickle
import random
import os
import math
import threading

# argv
# ==================== 命令行参数解析 ====================
os.environ["CUDA_VISIBLE_DEVICES"] = argv[1]  # 指定使用哪块GPU（例如 "0"）
target_dir = argv[2]                          # 模型文件所在目录，如'SPEONLY_TPM_SEL/Ath_only'
target_upstream = int(argv[3])                # 启动子上游长度（例如2000）
target_downstream = int(argv[4])              # 启动子下游长度（例如1000）

# 以下为调试时可用的硬编码参数（注释掉）
#os.environ["CUDA_VISIBLE_DEVICES"] = '0'
#target_dir = 'SPEONLY_TPM_SEL/Ath_only'
#target_upstream = 2000
#target_downstream = 1000

# 预测时的批尺寸
batch_size_test=128

# one-hot encoding
# ==================== One-hot 编码函数 ====================
nts={'A':0,'C':1,'G':2,'T':3}  # 碱基到索引的映射
def one_hot_encoding(seq):
   one_hot_encoded=np.zeros(shape=(len(seq),4))
   for i,nt in enumerate(seq):
      one_hot_encoded[i,nts[nt]]=1
   return one_hot_encoded

# load data
# ==================== 加载原始数据 ====================
# 数据包含每个基因的启动子序列(pro_seqs)、终止子序列(ter_seqs)及其他信息
with open('./data3.pickle','rb') as f:
   data=pickle.load(f)

indices=[]     # 符合条件的基因索引列表
predictors=[]  # 拼接后的序列 (启动子部分 + 终止子部分)，将作为模型输入

# 遍历所有基因
for index,pro,ter in zip(range(data.shape[0]),data['pro_seqs'],data['ter_seqs']):
   # 仅保留启动子和终止子序列长度均为10000的基因
   if len(str(pro))==10000 and len(str(ter))==10000:
      # 截取启动子部分：以5000为中心，取上游target_upstream到下游target_downstream
      pro=pro[(5000-target_upstream):(5000+target_downstream)]
      # 截取终止子部分：对称地，取中心点附近的反向片段
      # （注意：终止子的截取与启动子对称，上游对应target_downstream，下游对应target_upstream）
      ter=ter[(5000-target_downstream):(5000+target_upstream)]
      # 仅当序列中不含 'N' 时保留
      if ('N' not in pro) and ('N' not in ter): 
         indices.append(index)
         # 将启动子和终止子片段拼接为一条序列（启动子在前，终止子在后）
         predictors.append(pro+ter)

# 转换为 numpy 数组
indices=np.array(indices)
predictors=np.array(predictors)

# load model paths
# ==================== 获取所有符合长度条件的模型路径 ====================
model_paths = []
for root,dirs,files in os.walk(target_dir):
   model_paths += [os.path.join(root,file) for file in files]

# 筛选出文件名中包含 "upstream_downstream" 组合的模型文件
model_paths = [x for x in model_paths if '%'.join([str(target_upstream),str(target_downstream)]) in x]

# ==================== 循环每个模型，进行预测并保存结果 ====================
for model_path in model_paths:
   print (model_path)              # 打印当前处理的模型路径
   model = load_model(model_path)  # 加载Keras模型

   model_name = model_path.split('/')[-1]         # 仅提取文件名
   result_name_base=model_name.replace('.h5','')  # 去掉扩展名，用作结果文件前缀
   parameters = model_name.split('%')             # 文件名中包含多个由%分隔的参数

   # 解析物种及处理方法（从文件名中）
   species_all=['Ath','Bdi','Bvu','Cre','Csa','Gma','Mtr','Osa','Ppa','Ptr','Sbi','Sit','Sly','Stu','Svi','Vvi','Zma']
   species_and_method_used = parameters[1]
   if species_and_method_used!='all':
      species_used,method_used=species_and_method_used.split('_')
      if method_used=='only':
         species_all=[species_used]  # 仅使用单一物种
      elif method_used=='exclude':
         species_all.remove(species_used)  # 排除某个物种
      else:
         print ("Error: Wrong method")

   # 任务类型：'both'（TPM+物种），'tpm' 或 'species'
   task = parameters[10]
   
   # data generator
   # ==================== 线程安全的数据生成器 ====================
   # 因为预测时使用多线程，需确保生成器线程安全
   class threadsafe_iter:
       # 创建一个线程安全的迭代器包装器
       def __init__(self, it):
           self.it = it
           self.lock = threading.Lock()
       def __iter__(self):
           return self
       def __next__(self):  # Python2 的迭代器方法，Python3 中为 __next__
           with self.lock:
               return next(self.it)

   def threadsafe_generator(f):
       # 装饰器：将普通生成器函数包装为线程安全的生成器
       def g(*a, **kw):
           return threadsafe_iter(f(*a, **kw))
       return g

   @threadsafe_generator
   def data_generation(seqs,batch_size):
     # 数据生成器：无限循环，每次产出一个批次的 one-hot 编码序列。
     # 参数 seqs：待编码的序列列表（字符串）。
     while True:
      for i in range(int(np.ceil(len(seqs)/float(batch_size)))):
         # 确定该批次的起止索引
         if i==np.ceil(len(seqs)/float(batch_size))-1:
            seqs_in_batch=seqs[(batch_size*i):]  # 最后一批可能不足 batch_size
         else:
            seqs_in_batch=seqs[(batch_size*i):(batch_size*(i+1))]
         # 对批次中的每条序列进行 one-hot 编码
         seqs_in_batch=np.array([one_hot_encoding(x) for x in seqs_in_batch])
         yield seqs_in_batch

   # 实例化测试数据生成器
   testing_generator=data_generation(predictors,batch_size_test)

   # 根据任务类型进行预测，并保存结果
   if task=='both':
      predicted_tpm,predicted_species=model.predict_generator(generator=testing_generator,
                                                              steps=int(np.ceil(len(predictors)/float(batch_size_test))),  # 总批次数
                                                              max_queue_size=50,
                                                              workers=1,
                                                              use_multiprocessing=False)
      predicted_tpm=np.squeeze(predicted_tpm)
      # 保存 TPM 预测结果，列名为结果文件名，行索引为基因原始索引
      pd.DataFrame(predicted_tpm,columns=[result_name_base],index=indices).to_csv(result_name_base+"%tpm.csv")
      # 保存物种预测概率，列名为各物种名
      pd.DataFrame(predicted_species,columns=species_all,index=indices).to_csv(result_name_base+"%species.csv")
   elif task=='tpm':
      predicted_tpm=model.predict_generator(generator=testing_generator,
                                            steps=int(np.ceil(len(predictors)/float(batch_size_test))),
                                            max_queue_size=50,
                                            workers=1,
                                            use_multiprocessing=False)
      predicted_tpm=np.squeeze(predicted_tpm)
      pd.DataFrame(predicted_tpm,columns=[result_name_base],index=indices).to_csv(result_name_base+"%tpm.csv")
   elif task=='species':
      predicted_species=model.predict_generator(generator=testing_generator,
                                                steps=int(np.ceil(len(predictors)/float(batch_size_test))),
                                                max_queue_size=50,
                                                workers=1,
                                                use_multiprocessing=False)
      pd.DataFrame(predicted_species,columns=species_all,index=indices).to_csv(result_name_base+"%species.csv")
   
   # 释放模型并清除Keras会话，避免内存累积
   del model
   K.clear_session()
