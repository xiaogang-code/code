"""
配置文件 - 身高体重数据生成参数 (GPU版本)
"""
import torch

# CUDA设备配置
DEVICE_CONFIG = {
    'use_cuda': True,           # 是否使用CUDA
    'device': 'cuda:0',         # 设备选择
    'batch_size': 1024,         # GPU批处理大小
    'dtype': torch.float32      # 数据类型
}

# 性别分布比例
GENDER_DISTRIBUTION = {
    'male': 0.5,
    'female': 0.5
}

# 身高参数（单位：厘米）
HEIGHT_PARAMS = {
    'male': {
        'mean': 175.0,      # 平均身高
        'std': 8.0,         # 标准差
        'min': 150.0,       # 最小值
        'max': 210.0        # 最大值
    },
    'female': {
        'mean': 162.0,
        'std': 7.0,
        'min': 140.0,
        'max': 190.0
    }
}

# 体重指数参数
BMI_PARAMS = {
    'male': {
        'mean': 22.5,     # 平均BMI
        'std': 3.5,       # BMI标准差
        'min': 16.0,      # 最小BMI（过轻）
        'max': 35.0       # 最大BMI（肥胖）
    },
    'female': {
        'mean': 21.0,
        'std': 3.8,
        'min': 15.0,
        'max': 32.0
    }
}

# 输出文件配置
OUTPUT_CONFIG = {
    'filename': 'data/height_weight_data_gpu.csv',  # 保存到data文件夹
    'encoding': 'utf-8',
    'delimiter': ','
}

# 数据生成配置
GENERATION_CONFIG = {
    'sample_size': 1000000,   # 生成100万条数据（展示GPU能力）
    'random_seed': 42,        # 随机种子
    'chunk_size': 100000      # 分块处理大小
}