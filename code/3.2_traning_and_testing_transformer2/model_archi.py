# encoding: utf-8
# =============================================================================
# 文件：1.model_archi.py
# 功能：定义基于 Transformer 的基因表达预测模型架构。
#      包含：词干 (stem) - 初始卷积 + 残差块 + 池化
#           卷积塔 (conv_tower) - 一系列卷积-残差-池化块，滤波器数量按指数增长
#           多头自注意力 (MHA) - Transformer 编码器层，位于卷积塔之后
#           MLP 模块：用于 Transformer 中的前馈网络（FFN）
#           最终的输出头 (final) - 裁剪、卷积、展平，可根据任务类型返回对应输出。
# =============================================================================

from tensorflow.keras.layers import *
import math

### 工具函数
# -----------------------------------------------------------------------------
# 工具函数：生成指数间隔的整数列表
# 参数：
#      start (int): 序列的第一个值（近似下界）。
#      end (int): 序列的最后一个值（近似上界）。
#      num (int): 要生成的数值个数。
#      divisible_by (int): 舍入的步长（例如 128 可确保滤波器数量为 128 的倍数）。
# 返回：
#      list of int: 指数分布的整数列表。
# 用于在给定的 start 和 end 之间生成 num 个按指数增长的滤波器数量，并保证结果能被 divisible_by 整除。
# 例如 exponential_linspace_int(32, 256, 4, divisible_by=128) 可能返回 [32, 64, 128, 256]
# -----------------------------------------------------------------------------
def exponential_linspace_int(start, end, num, divisible_by = 1):
   def _round(x):
      # 四舍五入到最近的 divisible_by 的倍数
      return int(round(x / divisible_by) * divisible_by)
   # 计算指数增长的底数
   base = math.exp(math.log(end / start) / (num - 1))
   # 生成列表
   return [_round(start * base**i) for i in range(num)]

### 基础层/模块
# -----------------------------------------------------------------------------
# 池化模块：根据 kind 选择最大池化或平均池化（此处仅最大池化）
# 参数：
#      pool_size (int): 池化核尺寸。
#      kind (str): 池化类型（'max'）。
# 返回：
#      keras Layer: MaxPool1D 层（若类型无效则抛出 ValueError）。
# -----------------------------------------------------------------------------
def pooling_module(pool_size=6, kind='max'):
  if kind == 'max':
    return MaxPool1D(pool_size=pool_size, padding='same')
  else:
    raise ValueError('Invalid pooling type')

# -----------------------------------------------------------------------------
# 批量归一化（BatchNorm）后接 GELU 激活。
# BatchNorm + GELU 激活组合，先进行批标准化（momentum=0.9，可学习的 scale），然后应用 GELU 激活函数。
# 在 Transformer 类网络中常用 LayerNorm，但这里使用的是 BatchNorm + GELU
# 参数：
#      x (tensor): 输入张量。
# 返回：
#      tensor: 经标准化并激活后的张量。
# -----------------------------------------------------------------------------
def BatchActivate(x):
    # momentum=0.9 控制滑动平均的动量；scale=True 表示引入可学习的缩放参数
    x = BatchNormalization(momentum=0.9, scale=True)(x)#momentum？
    x = Activation('gelu')(x)
    return x

# convblock
# -----------------------------------------------------------------------------
# 卷积块 (convolution_block)，可选择性在前面加入 BatchActivate。
# 如果 activation 为 True，则在卷积前先应用 BatchActivate。
# 参数：
#      x (tensor): 输入。
#      filters (int): 输出滤波器数量。
#      size (int): 卷积核尺寸（默认 1，即逐点卷积）。
#      strides (int): 卷积步长。
#      padding (str): 填充方式。
#      activation (bool): 是否在卷积前应用 BatchActivate。
# 返回：
#      tensor: Conv1D 的输出。
# -----------------------------------------------------------------------------
def convolution_block(x, filters, size=1, strides=1, padding='same', activation=True):
    if activation == True:
        x = BatchActivate(x)
    x = Conv1D(filters, size, strides=strides, padding=padding)(x)
    return x

# residual_block
# -----------------------------------------------------------------------------
# 残差块 (residual_block)，可选择在相加后进行批标准化/激活。
# 将跳跃连接 short_x 与当前张量 x 相加（两者形状必须相同）。
# 若 batch_activate=True，会在相加后额外做一次 BatchActivate。
# 参数：
#      x (tensor): 主分支张量（通常经过处理）。
#      short_x (tensor): 捷径张量（恒等映射或变换后的结果）。
#      batch_activate (bool): 若为 True，在相加后应用 BatchActivate。
#      conv_activate (bool): 当前未使用的标志，为兼容性保留。
# 返回：
#      tensor: (short_x + x) 的结果，必要时经过 BatchActivate。
# -----------------------------------------------------------------------------
def residual_block(x,short_x,batch_activate = False,conv_activate=True):
    x = Add()([short_x, x])
    if batch_activate:
        x = BatchActivate(x)
    return x

### 网络结构模块
# -----------------------------------------------------------------------------
# 词干 (stem) 模块：初始特征提取块：一次大卷积 → 1×1 卷积分支 → 残差连接 → 4 倍池化下采样。
# 作用：将原始的一维序列（DNA one-hot）映射到高维特征空间，并进行初步的卷积、残差连接和池化。
# 初始处理块（stem），用于提取低级特征。
# 步骤：
#      1. 一维卷积（使用 Filter 个滤波器，卷积核大小为 Kernel_Size）
#      2. 一条残差连接：将经过 BatchActivate -> 1×1 卷积的分支与原始卷积输出相加
#      3. 4 倍最大池化（下采样）
# 参数：
#      x (tensor): 输入张量，形状 (batch, steps, channels)。
#      Kernel_Size (int): 第一个卷积层的核大小。
#      Pad (str): 填充方式。
#      Stride (int): 第一个卷积层的步长。
#      Filter (int): 第一个卷积层的滤波器数量（默认 128）。
#      pooling_type (str): 传递给 pooling_module 的池化类型。
# 返回：
#      tensor: stem 的输出。
# -----------------------------------------------------------------------------
def stem(x, Kernel_Size=15, Pad='same', Stride=1, Filter=128, pooling_type='max'):
    name='stem'
    # 初始卷积
    x=Conv1D(filters=Filter,kernel_size=Kernel_Size,padding=Pad,strides=Stride, name=name)(x)
    # 保存一份，用于后面的残差连接
    x_forres=x
    # 1x1 卷积进行通道调整
    x=convolution_block(x,Filter, size = 1, activation=True)
    # 残差连接：将刚才的 1x1 卷积结果与原始卷积结果相加
    x=residual_block(x,x_forres)
    # 使用 4 倍池化进行下采样
    x=pooling_module(pool_size=4, kind=pooling_type)(x)
    return x

# -----------------------------------------------------------------------------
# 卷积塔 (conv_tower)：多个卷积+残差+池化模块的堆叠
# 参数：
#   tower_poolsize    : 每个塔层内部的池化窗口大小
#   kernel_size       : 5x1 卷积核大小（主分支中使用）
#   conv_tower_num    : 塔的层数
#   dim               : 当前特征维度（通道数）
#   pooling_type      : 池化类型（'max' 或 'avg'）
# 操作：每一层：
#   1) 用 5x1 卷积提取特征（主分支）
#   2) 主分支再经过 1x1 卷积
#   3) 将主分支的结果与原始输入（跳跃连接）相加
#   4) 池化减小序列长度
# 滤波器数量按指数规律从 dim//2 增长到 dim（由 exponential_linspace_int 生成）

# 卷积塔(conv_tower): 由一系列卷积-残差-池化块堆叠而成。
# 每个块的滤波器数量从 dim/2 指数增长到 dim，由 `exponential_linspace_int` 生成（舍入到 128 的倍数）。
# 每个块内部：
#      - 5×1 卷积提取特征 + 激活（主分支）
#      - 主分支再 1×1 卷积 + 激活（捷径分支）
#      - 将主分支的结果与原始输入（跳跃连接）残差相加
#      - 池化层
# 参数：
#      x (tensor): 来自上一阶段的输入（例如 stem 的输出）。
#      tower_poolsize (int): 每个池化层的核大小。
#      kernel_size (int): 5× 卷积的核大小（从配置传入，但代码中硬编码了 size=5，留意）。
#      conv_tower_num (int): 卷积-残差块的数量。
#      dim (int): 最大滤波器维度。
#      pooling_type (str): 池化类型。
# 返回：
#      tensor: 卷积塔的输出。
# -----------------------------------------------------------------------------
def conv_tower(x,tower_poolsize,kernel_size,conv_tower_num,dim,pooling_type='max'):
    # 生成各层的通道数列表
    filter=exponential_linspace_int(dim//2, dim, conv_tower_num, divisible_by = 128)
    for filter_num in filter:
        # 主分支：5×1 卷积 + 激活
        x_forres=convolution_block(x, filter_num, size = 5, activation=True, padding='same')
        # 捷径分支：1×1 卷积 + 激活
        x=convolution_block(x_forres, filter_num, size = 1, activation=True)
        # 残差相加
        x=residual_block(x,x_forres)
        # 池化
        x=pooling_module(pool_size=tower_poolsize, kind=pooling_type)(x)
        # 打印当前张量形状，供调试
        print(x.shape)
    return x

# -----------------------------------------------------------------------------
# MLP 模块：用于 Transformer 中的前馈网络（FFN）
# 结构：LayerNorm → Dense(dim*2) → Dropout(0.15) → ReLU → Dense(dim) → Dropout(dropout_rate)
# 参数：
#      x (tensor): 输入，形状 (..., dim)。
#      dim (int): 特征维度。
#      dropout_rate (float): 第二个 Dropout 层的丢弃率。
# 返回：
#      tensor: MLP 的输出。
# -----------------------------------------------------------------------------
def mlp(x,dim,dropout_rate=0.3):
    x=LayerNormalization()(x)
    x=Dense(dim*2,activation='linear')(x)
    x=Dropout(0.15)(x)  # 第一个全连接层后的固定丢弃率
    x=Activation('relu')(x)
    x=Dense(dim,activation='linear')(x)
    x=Dropout(dropout_rate)(x)  # 可配置的丢弃率
    return x

# -----------------------------------------------------------------------------
# 多头自注意力（MHA）模块 —— Transformer 编码器层。
# 重复 num_transformer_layers 次 Transformer 块，每个块包含：
#      1. 自注意力：LayerNorm -> MultiHeadAttention (key_dim=32, num_heads=heads) -> Dropout -> 残差连接
#      2. MLP：LayerNorm -> Dense*2 -> ReLU -> Dense -> Dropout -> 残差连接
# 参数：
#      x (tensor): 输入，形状 (batch, steps, dim)。
#      dim (int): 特征维度（必须与 x 的最后一维相同）。
#      num_transformer_layers (int): MHA 块的层数。
#      heads (int): 注意力头的数量。
#      dropout_rate (float): 注意力和 MLP 中的丢弃率。
# 返回：
#      tensor: 经过所有 Transformer 层后的输出。
# -----------------------------------------------------------------------------
def MHA(x,dim,num_transformer_layers,heads=2,dropout_rate=0.3):
    for i in range(num_transformer_layers):
        # ----------- 自注意力分支 (自注意力 + 残差) -----------
        x_forres=x
        x=LayerNormalization()(x)
        # key_dim 固定为 32，即每个注意力头的 key/query/value 的维度
        # 可根据需要将其设为可配置参数
        x=MultiHeadAttention(heads,32)(x,x)  # 自注意力：Q=K=V=x
        x=Dropout(dropout_rate)(x)
        x=residual_block(x,x_forres)  # 残差连接

        # ----------- MLP 分支 (MLP + 残差) -----------
        x_forres=x
        x=mlp(x,dim,dropout_rate=dropout_rate)
        x=residual_block(x,x_forres)  # 残差连接
    return x

# -----------------------------------------------------------------------------
# 最终输出头 (final)
# 按照传入的超参数列表依次调用 stem → conv_tower → MHA → final，最终返回完整模型的输出。
# 将 Transformer 的输出经过裁剪、卷积压缩、Dropout、GELU 后展平，
# 再根据任务类型添加对应的输出层：
#     'both'    → 两个头：TPM (softplus 激活) + 物种分类 (softmax)
#     'tpm'     → 仅 TPM 回归头
#     'species' → 仅物种分类头
# 参数：
#      x (tensor): 输入张量（来自 MHA / 卷积塔之后）。
#      dim (int): 特征维度。
#      task (str): 任务类型，可选 'both', 'tpm', 'species'。
#      n_species (int): 物种类别数。
#      crop_len (int): Cropping1D 的裁剪长度（从两端移除的点数）。
#      dropout_rate (float): 1×1 卷积后的丢弃率。
# 返回：
#      tensor 或 tensor 元组：预测头。
# -----------------------------------------------------------------------------
def final(x,dim,task,n_species,crop_len=0,dropout_rate=0.3):
   # 可选：裁剪掉一些边缘位置（通常为 0）
   x=Cropping1D(cropping=crop_len)(x)
   # 1x1 卷积将通道数扩展到 2*dim
   x=convolution_block(x,2*dim,size=1)
   x=Dropout(dropout_rate)(x)
   x=Activation('gelu')(x)
   x = Flatten()(x)
   if task=='both':
      # TPM（正值，使用 softplus 激活）
      x1=Dense(1,activation = 'softplus',name='tpm_output')(x)
      # 物种分类
      x2=Dense(n_species,activation = 'softmax',name='species_output')(x)
      return x1,x2
   if task=='tpm':
      x1=Dense(1,activation = 'softplus',name='tpm_output')(x)
      return x1
   if task=='species':
      x2=Dense(n_species,activation = 'softmax',name='species_output')(x)
      return x2

# -----------------------------------------------------------------------------
# 主构建函数 procheck（promoter check?）
# 输入：
#   x          - 原始输入张量（DNA 序列 one‑hot）
#   task       - 任务类型 ('tpm', 'species', 'both')
#   parameters - 超参数列表：共 9 个元素
#                [stem_size, tower_poolsize, conv_kernel_size, dim, conv_tower_num,
#                 num_transformer_layers, attention_heads, pool_choose, dropout_rate]
#   n_species  - 物种分类的类别数
# 返回：模型的输出张量（根据 task）
# 完整的模型组装函数，接受超参数列表，构建完整的 CNN‑Transformer 模型。
# 参数：
#      x (tensor): 输入层 / 张量。
#      task (str): 任务类型（'both', 'tpm', 'species'）。
#      parameters (list): 超参数列表，9个元素，依次为：
#           [stem_size, tower_poolsize, conv_kernel_size, dim, conv_tower_num, 
#            num_transformer_layers, attention_heads, pool_choose, dropout_rate]
#      n_species (int): 物种类别数。
# 返回：
#      tensor 或 tuple: 由 `final` 定义的模型输出。
# -----------------------------------------------------------------------------
def procheck(x,task,parameters,n_species):
   # 将参数中的数字字符串转换为 int，其余保留原样
   parameters = [int(i) if i.isdigit() else i for i in parameters]
   
   # 模型超参
   # stem_size: 主干输入块通道数，网络最前端下采样卷积的输出维度
   # tower_poolsize: 卷积塔内池化核尺寸，控制每层特征图下采样幅度
   # conv_kernel_size: 卷积核大小
   # dim: 统一基础隐层维度，卷积、Transformer共享基准通道数
   # conv_tower_num: 卷积塔堆叠层数，前置卷积特征提取模块重复次数
   # num_transformer_layers: Transformer编码器层数，自注意力模块堆叠数
   # attention_heads: 多头注意力头数，多头拆分提升特征捕捉能力
   # pool_choose: 池化方式选择
   # dropout_rate: 随机失活概率，0~1，抑制过拟合
   stem_size, tower_poolsize, conv_kernel_size, dim, conv_tower_num, num_transformer_layers, \
   attention_heads, pool_choose, dropout_rate = parameters
   dropout_rate=float(dropout_rate)
   
   # Step 1: STEM
   Stem=stem(x, Kernel_Size=stem_size, Pad='same', Stride=1, Filter=dim//2, pooling_type=pool_choose)
   
   # Step 2: Conv Tower
   Conv_tower=conv_tower(Stem, tower_poolsize, conv_kernel_size, conv_tower_num, dim, pooling_type=pool_choose)
   
   # Step 3: Transformer (MHA)
   Mha=MHA(Conv_tower, dim, num_transformer_layers, heads=attention_heads, dropout_rate=dropout_rate)
   
   # Step 4: Final output head
   Final=final(Mha, dim, task, n_species, crop_len=0, dropout_rate=dropout_rate)
   return Final

