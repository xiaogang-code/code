"""
工具函数 (GPU版本)
"""
import json
import yaml
import torch
import pandas as pd
import numpy as np
from typing import Dict, Any, List
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
from pathlib import Path


def check_cuda_availability() -> Dict:
    """检查CUDA可用性"""
    info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'devices': []
    }

    if info['cuda_available']:
        for i in range(info['device_count']):
            device_info = {
                'name': torch.cuda.get_device_name(i),
                'capability': torch.cuda.get_device_capability(i),
                'memory': torch.cuda.get_device_properties(i).total_memory / 1e9
            }
            info['devices'].append(device_info)

    return info


def print_system_info():
    """打印系统信息"""
    print("=" * 60)
    print("系统信息")
    print("=" * 60)

    # PyTorch信息
    print(f"PyTorch版本: {torch.__version__}")

    # CUDA信息
    cuda_info = check_cuda_availability()
    print(f"CUDA可用: {cuda_info['cuda_available']}")

    if cuda_info['cuda_available']:
        print(f"CUDA设备数: {cuda_info['device_count']}")
        for i, device in enumerate(cuda_info['devices']):
            print(f"  设备 {i}: {device['name']}")
            print(f"    计算能力: {device['capability'][0]}.{device['capability'][1]}")
            print(f"    显存: {device['memory']:.2f} GB")

    # Python信息
    import sys
    print(f"Python版本: {sys.version}")

    print("=" * 60)


def load_config_gpu(config_path: str) -> Dict[str, Any]:
    """
    加载GPU配置

    Args:
        config_path: 配置文件路径

    Returns:
        Dict: 配置字典
    """
    if config_path.endswith('.json'):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    elif config_path.endswith('.yaml') or config_path.endswith('.yml'):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    else:
        raise ValueError("不支持的文件格式，请使用 .json 或 .yaml 文件")

    # 确保使用正确的数据类型
    for gender in ['male', 'female']:
        for param_type in ['height_params', 'bmi_params']:
            if gender in config.get(param_type, {}):
                for key in ['mean', 'std', 'min', 'max']:
                    if key in config[param_type][gender]:
                        config[param_type][gender][key] = float(config[param_type][gender][key])

    return config


def create_sample_config_gpu() -> Dict[str, Any]:
    """
    创建GPU示例配置

    Returns:
        Dict: 示例配置
    """
    return {
        'device_config': {
            'use_cuda': True,
            'device': 'cuda:0',
            'batch_size': 1024,
            'dtype': 'float32'
        },
        'gender_distribution': {
            'male': 0.5,
            'female': 0.5
        },
        'height_params': {
            'male': {
                'mean': 175.0,
                'std': 8.0,
                'min': 150.0,
                'max': 210.0
            },
            'female': {
                'mean': 162.0,
                'std': 7.0,
                'min': 140.0,
                'max': 190.0
            }
        },
        'bmi_params': {
            'male': {
                'mean': 22.5,
                'std': 3.5,
                'min': 16.0,
                'max': 35.0
            },
            'female': {
                'mean': 21.0,
                'std': 3.8,
                'min': 15.0,
                'max': 32.0
            }
        },
        'sample_size': 1000000,
        'random_seed': 42,
        'chunk_size': 100000,
        'output_filename': 'data/height_weight_data_gpu.csv',
        'encoding': 'utf-8',
        'delimiter': ','
    }


def export_statistics_gpu(df: pd.DataFrame, output_file: str = 'data/statistics_gpu.json'):
    """
    导出GPU数据统计信息

    Args:
        df: 数据框
        output_file: 输出文件路径
    """
    # 确保目录存在
    filepath = Path(output_file)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        'generation_info': {
            'timestamp': datetime.now().isoformat(),
            'total_records': len(df),
            'data_size_mb': df.memory_usage(deep=True).sum() / (1024 * 1024)
        },
        'gender_distribution': df['gender'].value_counts().to_dict(),
        'bmi_category_distribution': df['bmi_category'].value_counts().to_dict(),
        'descriptive_stats': {
            'height': df['height'].describe().to_dict(),
            'weight': df['weight'].describe().to_dict(),
            'bmi': df['bmi'].describe().to_dict()
        },
        'correlation_matrix': {
            'height_weight': float(df['height'].corr(df['weight'])),
            'height_bmi': float(df['height'].corr(df['bmi'])),
            'weight_bmi': float(df['weight'].corr(df['bmi']))
        }
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False, default=str)

    print(f"统计信息已导出到 {output_file}")


def visualize_data(df: pd.DataFrame, output_dir: str = 'data/plots'):
    """
    可视化数据分布

    Args:
        df: 数据框
        output_dir: 输出目录
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # 设置样式
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")

    # 1. 身高分布图
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    for gender in ['male', 'female']:
        sns.histplot(df[df['gender'] == gender]['height'],
                     label=gender, alpha=0.6, kde=True)
    plt.title('身高分布')
    plt.xlabel('身高 (cm)')
    plt.ylabel('频数')
    plt.legend()

    # 2. 体重分布图
    plt.subplot(2, 2, 2)
    for gender in ['male', 'female']:
        sns.histplot(df[df['gender'] == gender]['weight'],
                     label=gender, alpha=0.6, kde=True)
    plt.title('体重分布')
    plt.xlabel('体重 (kg)')
    plt.ylabel('频数')
    plt.legend()

    # 3. BMI分类分布
    plt.subplot(2, 2, 3)
    bmi_counts = df['bmi_category'].value_counts()
    plt.pie(bmi_counts.values, labels=bmi_counts.index, autopct='%1.1f%%')
    plt.title('BMI分类分布')

    # 4. 身高体重散点图
    plt.subplot(2, 2, 4)
    scatter = plt.scatter(df['height'], df['weight'],
                          c=df['bmi'], alpha=0.5, cmap='viridis')
    plt.colorbar(scatter, label='BMI')
    plt.title('身高 vs 体重')
    plt.xlabel('身高 (cm)')
    plt.ylabel('体重 (kg)')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/data_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 额外的图表：按性别的身高体重关系
    plt.figure(figsize=(10, 6))
    for gender, color in zip(['male', 'female'], ['blue', 'red']):
        gender_data = df[df['gender'] == gender]
        plt.scatter(gender_data['height'], gender_data['weight'],
                    alpha=0.3, label=gender, color=color)

    plt.title('身高 vs 体重（按性别）')
    plt.xlabel('身高 (cm)')
    plt.ylabel('体重 (kg)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/height_weight_by_gender.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 额外的图表：BMI分布
    plt.figure(figsize=(10, 6))
    for gender in ['male', 'female']:
        sns.kdeplot(df[df['gender'] == gender]['bmi'],
                    label=gender, fill=True, alpha=0.5)

    plt.title('BMI分布（按性别）')
    plt.xlabel('BMI')
    plt.ylabel('密度')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/bmi_distribution_by_gender.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"可视化图表已保存到 {output_dir}/")


def print_data_preview(df: pd.DataFrame, n_rows: int = 5):
    """
    打印数据预览

    Args:
        df: 数据框
        n_rows: 显示的行数
    """
    print("\n数据预览:")
    print("=" * 60)
    print(df.head(n_rows).to_string())
    print("=" * 60)

    print("\n数据摘要:")
    print(df.describe().round(2).to_string())

    print("\nBMI分类分布:")
    bmi_dist = df['bmi_category'].value_counts()
    for category, count in bmi_dist.items():
        percentage = count / len(df) * 100
        print(f"  {category}: {count} ({percentage:.1f}%)")

    print("\n性别分布:")
    gender_dist = df['gender'].value_counts()
    for gender, count in gender_dist.items():
        percentage = count / len(df) * 100
        print(f"  {gender}: {count} ({percentage:.1f}%)")