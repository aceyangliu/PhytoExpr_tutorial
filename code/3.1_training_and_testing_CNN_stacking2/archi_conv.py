# =============================================================================
# 文件：archi_conv.py
# 功能：定义 CNN（卷积神经网络）基学习器的各种架构，供 CNN+Stacking 集成模型使用。
#       每个函数根据传入的超参数构建一个一维卷积网络，支持单任务（TPM 回归 或 物种分类）
#       或多任务（同时预测 TPM 和物种）输出。
# =============================================================================

from keras.layers import *
from keras.models import Model

# -----------------------------------------------------------------------------
# 卷积块
# 该块包含：两个连续的 Conv1D（ReLU 激活） → 最大池化 → Dropout
# 参数：
#   x            - 输入张量
#   filters      - 卷积过滤器数量
#   kernel_size  - 卷积核大小
#   padding      - 填充方式 ('same' 或 'valid')
#   dilation_rate- 膨胀率
#   pool_size    - 池化窗口大小
#   dropout      - Dropout 率
# -----------------------------------------------------------------------------
def conv_block(x, filters, kernel_size, padding, dilation_rate, pool_size, dropout):
   # 第一层卷积：参数先转换为正确的数值类型（超参数可能以字符串传入）
   x=Conv1D(int(float(filters)),
            kernel_size=int(float(kernel_size)),
            padding=padding,
            dilation_rate=int(float(dilation_rate)),
            activation='relu')(x)
   # 第二层卷积：与第一层完全相同的设置
   x=Conv1D(int(float(filters)),
            kernel_size=int(float(kernel_size)),
            padding=padding,
            dilation_rate=int(float(dilation_rate)),
            activation='relu')(x)
   # 最大池化，减少序列长度
   x=MaxPooling1D(pool_size=int(float(pool_size)),padding=padding)(x)
   # Dropout 防止过拟合
   x=Dropout(float(dropout))(x)
   # 返回处理后的张量
   return x

# -----------------------------------------------------------------------------
# 全连接隐藏层块
# 包含：全连接层（ReLU） → Dropout
# -----------------------------------------------------------------------------
def dense_block(x, units, dropout):
   # 全连接层：units 参数（全连接层神经元数量）转换为整数，激活函数为 ReLU
   x=Dense(int(float(units)),activation='relu')(x)
   # Dropout 防止过拟合
   x=Dropout(float(dropout))(x)
   return x

# -----------------------------------------------------------------------------
# 最终的输出全连接层（不包含 Dropout）
# 参数：
#   name       - 层的名称（例如 'tpm_output' 或 'species_output'）
#   activation - 激活函数（回归用 'relu' 或 'softplus'，分类用 'softmax'）
# -----------------------------------------------------------------------------
def dense_block_end(x, units, dropout, activation, name):
   # 最终全连接层：units 参数转换为整数，激活函数根据任务类型设置，层命名以便模型输出识别
   x=Dense(int(float(units)),activation=activation,name=name)(x)
   return x

#################################################################################################
################################################################################
# 以下为 6 种 CNN 架构的构建函数，命名规则为 build_C{m}D{n}
#   C{m} 表示卷积块的数量（2, 3, 4）
#   D{n} 表示每个输出分支的全连接层数（2 或 3，包含最后的输出层）
#   下面定义了6种：C2D3, C3D3, C4D3; C2D2, C3D2, C4D2
# 每个函数接收相同的参数：
#   x          - 输入张量（形状：batch, sequence_length, 4）
#   task       - 字符串：'tpm'、'species' 或 'both'，决定输出哪些头
#   parameters - 包含所有超参数的列表（长度固定）
#   n_species  - 物种数（分类输出维度）
################################################################################
def build_C2D3(x, task, parameters, n_species):
   # 解析参数列表：前 12 个为两个卷积块的超参数，接着 12 个占位（此处模型不使用），
   # 最后 12 个为两个全连接分支的参数（每个分支 2 层隐藏层 + 输出层）
   # 卷积块 1 参数：filtersC1, kernel_sizeC1, paddingC1, dilation_rateC1, pool_sizeC1, dropoutC1
   # 卷积块 2 参数：filtersC2, kernel_sizeC2, paddingC2, dilation_rateC2, pool_sizeC2, dropoutC2
   # 全连接分支 1（TPM）参数：unitsB1D1, dropoutB1D1, unitsB1D2, dropoutB1D2
   # 全连接分支 2（物种）参数：unitsB2D1, dropoutB2D1, unitsB2D2, dropoutB2D2
   [filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1, \
   filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2, \
   _,_,_,_,_,_, \
   _,_,_,_,_,_, \
   unitsB1D1,dropoutB1D1,unitsB1D2,dropoutB1D2, \
   unitsB2D1,dropoutB2D1,unitsB2D2,dropoutB2D2]=parameters

   # 依次应用两个卷积块
   x=conv_block(x,filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1)
   x=conv_block(x,filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2)

   # 将卷积输出的三维特征图展平为一维特征向量，准备输入全连接层
   x=Flatten(name='flatten')(x) 

   # 根据任务决定是否构建 TPM 回归头（双任务或仅 TPM）
   if task=='both' or task=='tpm':
      x1=dense_block(x,unitsB1D1,dropoutB1D1)  # 第一个全连接隐藏层
      x1=dense_block(x1,unitsB1D2,dropoutB1D2)  # 第二个全连接隐藏层
      x1=dense_block_end(x1,1,0,activation='relu',name='tpm_output')  # 输出层：1 个神经元，ReLU 激活（回归输出）

   # 根据任务决定是否构建物种分类头（双任务或仅物种）
   if task=='both' or task=='species':
      x2=dense_block(x,unitsB2D1,dropoutB2D1)  # 第一个全连接隐藏层
      x2=dense_block(x2,unitsB2D2,dropoutB2D2)  # 第二个全连接隐藏层
      x2=dense_block_end(x2,n_species,0,activation='softmax',name='species_output')  # 输出层：n_species 个神经元，Softmax 激活（分类输出）

   # 返回对应的输出张量：如果是双任务，返回两个输出；否则根据任务类型返回对应输出
   if task=='both':
      return x1,x2
   elif task=='tpm':
      return x1
   elif task=='species':
      return x2 

# --------------------------------------------------------------------
# build_C3D3: 3 个卷积块 + 每个分支 2 层隐藏全连接（共 3 层全连接）
# 参数列表多出了第 3 卷积块的 6 个超参数，第 4 卷积块占位。
def build_C3D3(x,task,parameters,n_species,prefix=''):
   [filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1, \
   filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2, \
   filtersC3,kernel_sizeC3,paddingC3,dilation_rateC3,pool_sizeC3,dropoutC3, \
   _,_,_,_,_,_, \
   unitsB1D1,dropoutB1D1,unitsB1D2,dropoutB1D2, \
   unitsB2D1,dropoutB2D1,unitsB2D2,dropoutB2D2]=parameters

   x=conv_block(x,filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1)
   x=conv_block(x,filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2)
   x=conv_block(x,filtersC3,kernel_sizeC3,paddingC3,dilation_rateC3,pool_sizeC3,dropoutC3)

   x=Flatten(name=prefix+'flatten')(x)

   if task=='both' or task=='tpm':
      x1=dense_block(x,unitsB1D1,dropoutB1D1)
      x1=dense_block(x1,unitsB1D2,dropoutB1D2)
      x1=dense_block_end(x1,1,0,activation='relu',name=prefix+'tpm_output')

   if task=='both' or task=='species':
      x2=dense_block(x,unitsB2D1,dropoutB2D1)
      x2=dense_block(x2,unitsB2D2,dropoutB2D2)
      x2=dense_block_end(x2,n_species,0,activation='softmax',name=prefix+'species_output')

   if task=='both':
      return x1,x2
   elif task=='tpm':
      return x1
   elif task=='species':
      return x2

# --------------------------------------------------------------------
# build_C4D3: 4 个卷积块 + 每个分支 2 层隐藏全连接
# 参数列表包含了全部 4 个卷积块的超参数。
def build_C4D3(x,task,parameters,n_species,prefix=''):
   [filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1, \
   filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2, \
   filtersC3,kernel_sizeC3,paddingC3,dilation_rateC3,pool_sizeC3,dropoutC3, \
   filtersC4,kernel_sizeC4,paddingC4,dilation_rateC4,pool_sizeC4,dropoutC4, \
   unitsB1D1,dropoutB1D1,unitsB1D2,dropoutB1D2, \
   unitsB2D1,dropoutB2D1,unitsB2D2,dropoutB2D2]=parameters

   x=conv_block(x,filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1)
   x=conv_block(x,filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2)
   x=conv_block(x,filtersC3,kernel_sizeC3,paddingC3,dilation_rateC3,pool_sizeC3,dropoutC3)
   x=conv_block(x,filtersC4,kernel_sizeC4,paddingC4,dilation_rateC4,pool_sizeC4,dropoutC4)

   x=Flatten(name=prefix+'flatten')(x) 

   if task=='both' or task=='tpm':
      x1=dense_block(x,unitsB1D1,dropoutB1D1)
      x1=dense_block(x1,unitsB1D2,dropoutB1D2)
      x1=dense_block_end(x1,1,0,activation='relu',name=prefix+'tpm_output')

   if task=='both' or task=='species':
      x2=dense_block(x,unitsB2D1,dropoutB2D1)
      x2=dense_block(x2,unitsB2D2,dropoutB2D2)
      x2=dense_block_end(x2,n_species,0,activation='softmax',name=prefix+'species_output')

   if task=='both':
      return x1,x2
   elif task=='tpm':
      return x1
   elif task=='species':
      return x2

#################################################################################################
################################################################################
# 以下为全连接分支只有一层隐藏层的变体（D2 系列）
# 参数列表中相应的第二个隐藏层单元数和 Dropout 被占位符“_”取代。
################################################################################
def build_C2D2(x,task,parameters,n_species):
   [filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1, \
   filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2, \
   _,_,_,_,_,_, \
   _,_,_,_,_,_, \
   unitsB1D1,dropoutB1D1,_,_, \
   unitsB2D1,dropoutB2D1,_,_]=parameters

   x=conv_block(x,filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1)
   x=conv_block(x,filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2)
 
   x=Flatten(name='flatten')(x) 

   if task=='both' or task=='tpm':
      x1=dense_block(x,unitsB1D1,dropoutB1D1)
      x1=dense_block_end(x1,1,0,activation='relu',name='tpm_output')

   if task=='both' or task=='species':
      x2=dense_block(x,unitsB2D1,dropoutB2D1)
      x2=dense_block_end(x2,n_species,0,activation='softmax',name='species_output')

   if task=='both':
      return x1,x2
   elif task=='tpm':
      return x1
   elif task=='species':
      return x2  
  
def build_C3D2(x,task,parameters,n_species):
   [filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1, \
   filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2, \
   filtersC3,kernel_sizeC3,paddingC3,dilation_rateC3,pool_sizeC3,dropoutC3, \
   _,_,_,_,_,_, \
   unitsB1D1,dropoutB1D1,_,_, \
   unitsB2D1,dropoutB2D1,_,_]=parameters

   x=conv_block(x,filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1)
   x=conv_block(x,filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2)
   x=conv_block(x,filtersC3,kernel_sizeC3,paddingC3,dilation_rateC3,pool_sizeC3,dropoutC3)

   x=Flatten(name='flatten')(x) 

   if task=='both' or task=='tpm':
      x1=dense_block(x,unitsB1D1,dropoutB1D1)
      x1=dense_block_end(x1,1,0,activation='relu',name='tpm_output')

   if task=='both' or task=='species':
      x2=dense_block(x,unitsB2D1,dropoutB2D1)
      x2=dense_block_end(x2,n_species,0,activation='softmax',name='species_output')

   if task=='both':
      return x1,x2
   elif task=='tpm':
      return x1
   elif task=='species':
      return x2  

def build_C4D2(x,task,parameters,n_species):
   [filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1, \
   filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2, \
   filtersC3,kernel_sizeC3,paddingC3,dilation_rateC3,pool_sizeC3,dropoutC3, \
   filtersC4,kernel_sizeC4,paddingC4,dilation_rateC4,pool_sizeC4,dropoutC4, \
   unitsB1D1,dropoutB1D1,_,_, \
   unitsB2D1,dropoutB2D1,_,_]=parameters

   x=conv_block(x,filtersC1,kernel_sizeC1,paddingC1,dilation_rateC1,pool_sizeC1,dropoutC1)  
   x=conv_block(x,filtersC2,kernel_sizeC2,paddingC2,dilation_rateC2,pool_sizeC2,dropoutC2)  
   x=conv_block(x,filtersC3,kernel_sizeC3,paddingC3,dilation_rateC3,pool_sizeC3,dropoutC3)  
   x=conv_block(x,filtersC4,kernel_sizeC4,paddingC4,dilation_rateC4,pool_sizeC4,dropoutC4)  

   x=Flatten(name='flatten')(x) 

   if task=='both' or task=='tpm':
      x1=dense_block(x,unitsB1D1,dropoutB1D1)
      x1=dense_block_end(x1,1,0,activation='relu',name='tpm_output')

   if task=='both' or task=='species':
      x2=dense_block(x,unitsB2D1,dropoutB2D1)
      x2=dense_block_end(x2,n_species,0,activation='softmax',name='species_output')

   if task=='both':
      return x1,x2
   elif task=='tpm':
      return x1
   elif task=='species':
      return x2 

