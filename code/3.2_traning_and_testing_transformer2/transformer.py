# 基于Transformer的深度学习模型训练与预测脚本。
# 该脚本支持多种任务类型：TPM预测、物种分类，或两者同时进行（多任务学习）。
# 通过命令行参数配置模型架构、数据筛选、训练超参数等。
# 模型训练完成后会保存模型文件及预测结果CSV。

# transformer
import numpy as np
import pandas as pd
from tensorflow.keras.models import Model
from tensorflow.keras.layers import *
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from sys import argv
import pickle
import random
import os
import math
import threading
from model_archi import *  # 导入自定义模型架构函数

# all available species
# ==================== 全局参数：所有可能的物种列表 ====================
species_all=['Ath','Bdi','Bvu','Cre','Csa','Gma','Mtr','Osa','Ppa','Ptr','Sbi','Sit','Sly','Stu','Svi','Vvi','Zma']

# read parameters from the command line
# ==================== 从命令行读取运行参数 ====================
os.environ["CUDA_VISIBLE_DEVICES"] = argv[1]  # 指定GPU设备编号
species_and_method_used=argv[2]         # 物种筛选方式：'all' or 'species_only' or 'species_exclude'
predictor_type=argv[3]       # 输入序列类型：pro, ter, pro+ter
tpm_type=argv[4]             # 使用哪种TPM值：median, max, q95
div=argv[5]                  # 用于分折的列名：div1, div2, div3, div4, div5
test_group=int(argv[6])      # 测试折的编号：1,2,3,4,5
upstream=int(argv[7])        # 启动子上游截取长度
downstream=int(argv[8])      # 启动子下游截取长度
batch_size_train=int(argv[9])  # 训练批大小
batch_size_test=int(argv[10])  # 测试/验证批大小
task=argv[11]                  # 任务类型：both, tpm, species
if task=='both':
   species_weight=float(argv[12])  # 多任务学习时物种损失的权重
else:
   species_weight=argv[12]   # 单任务时此参数应为 'NA'，should be NA if it is not multi-task learning

# 剩余参数传递给模型架构函数，包括：
# stem_size, tower_poolsize, conv_kernel_size, dim, conv_tower_num, 
# num_transformer_layers, attention_heads, pool_choose, dropout_rate
parameters=argv[13:]

# load all data
# if data.pickle does not exist, load data and create pickle file
# else load pickle file
# ==================== 加载数据集 ====================
# 优先从本地 pickle 文件加载，若不存在则尝试从上级目录或当前目录加载 CSV 并生成 pickle 文件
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

# filter data by species
# 根据物种筛选方式调整物种列表
if species_and_method_used != 'all':
   species_used,method_used=species_and_method_used.split('_')
   if method_used=='only':
      species_all=[species_used]
   elif method_used=='exclude':
      species_all.remove(species_used)
   else:
      print ("Error: Wrong method")

# the function for one-hot encoding
# ==================== One-hot 编码函数 ====================
nts={'A':0,'C':1,'G':2,'T':3}
def one_hot_encoding(seq):
   one_hot_encoded=np.zeros(shape=(len(seq),4))
   for i,nt in enumerate(seq):
      one_hot_encoded[i,nts[nt]]=1
   return one_hot_encoded

#########################################################################################
# build predictors and targets
#########################################################################################
#########################################################################################
# 构建输入特征和标签
#########################################################################################

# 用于存储训练/验证数据的列表
genes=[]
species=[]
predictors=[]
targets=[]
groups=[]

# 用于存储跨物种测试数据的列表（仅测试集中不属于当前物种集合的片段）
genes_cross_species=[]
species_cross_species=[]
predictors_cross_species=[]
targets_cross_species=[]
groups_cross_species=[]

# 遍历每个基因，提取启动子-终止子序列，并进行长度筛选和截取
for gene,spe,pro,ter,tpm,group in zip(data['gene'],data['species'],data['pro_seqs'],data['ter_seqs'],data[tpm_type],data[div]):
   if len(str(pro))==10000 and len(str(ter))==10000:
      # 以5000bp为中心截取指定上下游长度
      pro=pro[(5000-upstream):(5000+downstream)]
      ter=ter[(5000-downstream):(5000+upstream)]
      # 仅当序列中不含 'N' 时才使用
      if ('N' not in pro) and ('N' not in ter): 
         if spe in species_all:
            # 属于当前训练的物种集合
            genes.append(gene)
            species.append(spe)
            if predictor_type=='pro':
               predictors.append(pro)
            elif predictor_type=='ter':
               predictors.append(ter)
            elif predictor_type=='pro+ter':
               predictors.append(pro+ter)
            # 对 TPM 进行 log10(x+1) 变换
            targets.append(np.log10(tpm+1))
            groups.append(group)
         else:
            # 跨物种样本：仅加入测试集（用于评估泛化能力）
            if group == test_group:
               genes_cross_species.append(gene)
               species_cross_species.append(spe)
               if predictor_type=='pro':
                  predictors_cross_species.append(pro)
               elif predictor_type=='ter':
                  predictors_cross_species.append(ter)
               elif predictor_type=='pro+ter':
                  predictors_cross_species.append(pro+ter)
               targets_cross_species.append(np.log10(tpm+1))
               groups_cross_species.append(group)

# 转换为 numpy 数组
genes=np.array(genes)
species=np.array(species)
predictors=np.array(predictors)
targets=np.array(targets)
groups=np.array(groups)

genes_cross_species=np.array(genes_cross_species)
species_cross_species=np.array(species_cross_species)
predictors_cross_species=np.array(predictors_cross_species)
targets_cross_species=np.array(targets_cross_species)
groups_cross_species=np.array(groups_cross_species)

# species to nums
# ==================== 将物种标签转换为 one-hot 编码 ====================
species2num = dict([(x,i) for i,x in enumerate(species_all)])
num2species = dict([(i,x) for i,x in enumerate(species_all)])
species_num=np.array([species2num[x] for x in species])
species_num=to_categorical(species_num,num_classes=len(species_all))  # one-hot 形式

# train/test splitting
# ==================== 训练集/测试集划分 ====================
train_indices=[i for i,x in enumerate(groups) if x!=test_group]  # 训练集索引
test_indices=[i for i,x in enumerate(groups) if x==test_group]   # 测试集索引
random.shuffle(train_indices)  # 打乱顺序，提高训练随机性
random.shuffle(test_indices)

species_train=species_num[train_indices] # (451130, 17)  # 训练集物种标签 (样本数, 17)
species_test=species_num[test_indices]   # (117199, 17)  # 测试集物种标签
species_names_test=species[test_indices]                 # 测试集物种名称（字符串）

predictors_train=predictors[train_indices]
predictors_test=predictors[test_indices]

targets_train=targets[train_indices]
targets_test=targets[test_indices]

genes_train=genes[train_indices]
genes_test=genes[test_indices]

# data generator
# ==================== 线程安全的数据生成器 ====================
class threadsafe_iter:
   def __init__(self, it):
      self.it = it
      self.lock = threading.Lock()
   def __iter__(self):
      return self
   def __next__(self):
      with self.lock:
         return self.it.__next__()

def threadsafe_generator(f):
   # 装饰器：将生成器函数转换为线程安全的生成器
   def g(*a, **kw):
      return threadsafe_iter(f(*a, **kw))
   return g

@threadsafe_generator
def data_generation(seqs,tpms,species,batch_size):
  # 数据生成器：无限循环，每次产出一个批次的 one-hot 编码序列及对应标签。
  # 根据任务类型动态选择输出的标签结构。
  while True:
   for i in range(int(np.ceil(len(seqs)/float(batch_size)))):  
      # 确定当前批次的样本范围
      if i==np.ceil(len(seqs)/float(batch_size))-1:
         seqs_in_batch=seqs[(batch_size*i):]
         tpms_in_batch=tpms[(batch_size*i):]
         species_in_batch=species[(batch_size*i):]
      else:
         seqs_in_batch=seqs[(batch_size*i):(batch_size*(i+1))]
         tpms_in_batch=tpms[(batch_size*i):(batch_size*(i+1))]
         species_in_batch=species[(batch_size*i):(batch_size*(i+1))]
      # 对序列进行 one-hot 编码
      seqs_in_batch=np.array([one_hot_encoding(x) for x in seqs_in_batch])
      if task=='both':
         # 多任务：输出字典
         yield seqs_in_batch,{'tpm_output':tpms_in_batch,'species_output':species_in_batch}
      elif task=='tpm':
         yield seqs_in_batch,tpms_in_batch
      elif task=='species':
         yield seqs_in_batch,species_in_batch

# 实例化训练和验证生成器
training_generator=data_generation(predictors_train,targets_train,species_train,batch_size_train)
validating_generator=data_generation(predictors_test,targets_test,species_test,batch_size_test)

# build the model
# ==================== 构建模型 ====================
# 确定输入长度：若使用 pro+ter，长度为两者之和，否则为单一区域长度
if predictor_type=='pro+ter':
   input_length=2*(upstream+downstream)
else:
   input_length=upstream+downstream

# 输入层
input=Input(shape=(input_length, 4))
# 调用自定义架构函数 procheck 构建 Transformer + CNN 混合模型
Procheck=procheck(input, task, parameters, len(species_all))
model=Model(inputs=input, outputs=Procheck)
model.summary()

total_params = model.count_params()

# training and testing
# ==================== 训练与验证 ====================
# 早停，若验证损失连续2轮不下降则停止
callbacks=[EarlyStopping(monitor='val_loss',patience=2,verbose=0,restore_best_weights=True)]
adam=Adam(learning_rate=0.0001, beta_1=0.9, beta_2=0.999, amsgrad=False)
if task=='both':
   # 多任务学习：分别设置损失权重
   loss_weights={'tpm_output':1,'species_output':species_weight}
   print('start compiling')
   model.compile(optimizer=adam,
                 loss={'tpm_output':'mean_squared_error','species_output':'categorical_crossentropy'},
                 loss_weights=loss_weights,
                 metrics={'tpm_output':'mse','species_output':'accuracy'})
   print('start training')
   model.fit_generator(generator=training_generator,
                       steps_per_epoch=int(np.ceil(len(species_train)/float(batch_size_train))),
                       epochs=100,
                       callbacks=callbacks,
                       validation_data=validating_generator,
                       validation_steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                       max_queue_size=50,
                       workers=1,
                       use_multiprocessing=False)
   # 在验证集上评估并记录指标
   val_loss,val_tpm_output_loss,val_species_output_loss,val_tpm_output_mse,val_species_output_accuracy = model.evaluate_generator(generator=validating_generator,
                                                        steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                                        max_queue_size=50,
                                                        workers=1,
                                                        use_multiprocessing=False)
   with open("SUMMARY_FILE","a+") as result_file:
      logtext="%".join(argv[:1]+argv[2:]+[str(total_params),str(val_species_output_loss)[:6],str(val_tpm_output_mse)[:6],str(val_species_output_accuracy)[:6]])
      result_file.write(logtext)
      result_file.write("\n")
   model_name="%".join(['MODEL',argv[2],argv[6],argv[11],str(val_species_output_loss)[:6],str(val_tpm_output_mse)[:6],str(val_species_output_accuracy)[:6]])
elif task=='tpm':
   model.compile(optimizer=adam,
                 loss='mean_squared_error',
                 metrics=['mse'])
   model.fit_generator(generator=training_generator,
                       steps_per_epoch=int(np.ceil(len(species_train)/float(batch_size_train))),
                       epochs=100,
                       callbacks=callbacks,
                       validation_data=validating_generator,
                       validation_steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                       max_queue_size=50,
                       workers=1,
                       use_multiprocessing=False)
   val_tpm_output_loss,val_tpm_output_mse = model.evaluate_generator(generator=validating_generator,
                                                                     steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                                                     max_queue_size=50,
                                                                     workers=1,
                                                                     use_multiprocessing=False)
   with open("SUMMARY_FILE","a+") as result_file:
      logtext="%".join(argv[:1]+argv[2:]+[str(total_params),'NA',str(val_tpm_output_mse)[:6],'NA'])
      result_file.write(logtext)
      result_file.write("\n")
   model_name="%".join(['MODEL',argv[2],argv[6],argv[11],'NA',str(val_tpm_output_mse)[:6],'NA'])
elif task=='species':
   model.compile(optimizer=adam,
                 loss='categorical_crossentropy',
                 metrics=['accuracy'])
   model.fit_generator(generator=training_generator,
                       steps_per_epoch=int(np.ceil(len(species_train)/float(batch_size_train))),
                       epochs=100,
                       callbacks=callbacks,
                       validation_data=validating_generator,
                       validation_steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                       max_queue_size=50,
                       workers=1,
                       use_multiprocessing=False)
   val_species_output_loss,val_species_output_accuracy = model.evaluate_generator(generator=validating_generator,
                                                                                  steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                                                                  max_queue_size=50,
                                                                                  workers=1,
                                                                                  use_multiprocessing=False)
   with open("SUMMARY_FILE","a+") as result_file:
      logtext="%".join(argv[:1]+argv[2:]+[str(total_params),str(val_species_output_loss)[:6],'NA',str(val_species_output_accuracy)[:6]])
      result_file.write(logtext)
      result_file.write("\n")
   model_name="%".join(['MODEL',argv[2],argv[6],argv[11],str(val_species_output_loss)[:6],'NA',str(val_species_output_accuracy)[:6]])
print(model_name)
# 保存训练好的模型
model.save(model_name)

###########################################################################################################################
###########################################################################################################################
# 预测与结果保存
###########################################################################################################################
print('Prediction')

# 为预测创建一个只产出序列的生成器（无需标签）
@threadsafe_generator
def test_generation(seqs,batch_size):
   while True:
      for i in range(int(np.ceil(len(seqs)/float(batch_size)))):  
         if i==np.ceil(len(seqs)/float(batch_size))-1:
            seqs_in_batch=seqs[(batch_size*i):]
         else:
            seqs_in_batch=seqs[(batch_size*i):(batch_size*(i+1))]
         seqs_in_batch=np.array([one_hot_encoding(x) for x in seqs_in_batch])
         yield seqs_in_batch

# 对测试集中属于目标物种的样本进行预测
testing_generator = test_generation(predictors_test,batch_size_test)

if task=='both':
   predicted_tpm,predicted_species=model.predict_generator(generator=testing_generator,
                                                           steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                                           max_queue_size=50,
                                                           workers=1,
                                                           use_multiprocessing=False)
   predicted_tpm=np.squeeze(predicted_tpm)
   # 构建包含索引、基因名、真实值、预测TPM和物种概率的数据框
   r1=pd.DataFrame({'indices':test_indices,'genes':genes_test,'TPM_obs':targets_test,'species_obs':species_names_test,'TPM_pred':predicted_tpm})
   r2=pd.DataFrame(predicted_species,columns=species_all)
   r1.reset_index(drop=True,inplace=True)
   r2.reset_index(drop=True,inplace=True)
   pd.concat([r1,r2],axis=1).to_csv(model_name+".csv")
   
   # 如果存在跨物种样本，也进行预测并保存
   if len(predictors_cross_species) != 0:
      cross_species_generator = test_generation(predictors_cross_species,batch_size_test)
      predicted_tpm,predicted_species=model.predict_generator(generator=cross_species_generator,
                                                              steps=int(np.ceil(len(predictors_cross_species)/float(batch_size_test))),
                                                              max_queue_size=50,
                                                              workers=1,
                                                              use_multiprocessing=False)
      predicted_tpm=np.squeeze(predicted_tpm)
      r1=pd.DataFrame({'groups':groups_cross_species,'genes':genes_cross_species,'TPM_obs':targets_cross_species,'species_obs':species_cross_species,'TPM_pred':predicted_tpm})
      r2=pd.DataFrame(predicted_species,columns=species_all)
      r1.reset_index(drop=True,inplace=True)
      r2.reset_index(drop=True,inplace=True)
      pd.concat([r1,r2],axis=1).to_csv(model_name+"%cross_species.csv")
elif task=='tpm':
   predicted_tpm=model.predict_generator(generator=testing_generator,
                                         steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                         max_queue_size=50,
                                         workers=1,
                                         use_multiprocessing=False)
   predicted_tpm=np.squeeze(predicted_tpm)
   r1=pd.DataFrame({'indices':test_indices,'genes':genes_test,'TPM_obs':targets_test,'species_obs':species_names_test,'TPM_pred':predicted_tpm})
   r1.to_csv(model_name+".csv")
   if len(predictors_cross_species) != 0:
      cross_species_generator = test_generation(predictors_cross_species,batch_size_test)
      predicted_tpm=model.predict_generator(generator=cross_species_generator,
                                            steps=int(np.ceil(len(predictors_cross_species)/float(batch_size_test))),
                                            max_queue_size=50,
                                            workers=1,
                                            use_multiprocessing=False)
      predicted_tpm=np.squeeze(predicted_tpm)
      r1=pd.DataFrame({'groups':groups_cross_species,'genes':genes_cross_species,'TPM_obs':targets_cross_species,'species_obs':species_cross_species,'TPM_pred':predicted_tpm})
      r1.to_csv(model_name+"%cross_species.csv")
elif task=='species':
   predicted_species=model.predict_generator(generator=testing_generator,
                                             steps=int(np.ceil(len(species_test)/float(batch_size_test))),
                                             max_queue_size=50,
                                             workers=1,
                                             use_multiprocessing=False)
   r1=pd.DataFrame({'indices':test_indices,'genes':genes_test,'TPM_obs':targets_test,'species_obs':species_names_test})
   r2=pd.DataFrame(predicted_species,columns=species_all)
   r1.reset_index(drop=True,inplace=True)
   r2.reset_index(drop=True,inplace=True)
   pd.concat([r1,r2],axis=1).to_csv(model_name+".csv")
   if len(predictors_cross_species) != 0:
      cross_species_generator = test_generation(predictors_cross_species,batch_size_test)
      predicted_species=model.predict_generator(generator=cross_species_generator,
                                                steps=int(np.ceil(len(predictors_cross_species)/float(batch_size_test))),
                                                max_queue_size=50,
                                                workers=1,
                                                use_multiprocessing=False)
      r1=pd.DataFrame({'groups':groups_cross_species,'genes':genes_cross_species,'TPM_obs':targets_cross_species,'species_obs':species_cross_species})
      r2=pd.DataFrame(predicted_species,columns=species_all)
      r1.reset_index(drop=True,inplace=True)
      r2.reset_index(drop=True,inplace=True)
      pd.concat([r1,r2],axis=1).to_csv(model_name+"%cross_species.csv")


