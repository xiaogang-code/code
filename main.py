"""
GPU加速的身高体重数据生成器 - 主程序
"""
import sys
import os
import time
from pathlib import Path
import torch  # 添加导入

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data_generator import HeightWeightGeneratorGPU, create_gpu_generator
from src.data_validator import DataValidator
from src.utils import (
    print_system_info,
    export_statistics_gpu,
    visualize_data,
    print_data_preview
)
from config.settings import *


def main():
    """GPU主函数"""
    print("=" * 70)
    print("GPU加速的身高体重数据生成器")
    print("=" * 70)

    # 打印系统信息
    print_system_info()

    # 创建配置
    config = {
        'device_config': DEVICE_CONFIG,
        'gender_distribution': GENDER_DISTRIBUTION,
        'height_params': HEIGHT_PARAMS,
        'bmi_params': BMI_PARAMS,
        'sample_size': GENERATION_CONFIG['sample_size'],
        'random_seed': GENERATION_CONFIG['random_seed'],
        'chunk_size': GENERATION_CONFIG['chunk_size'],
        'output_filename': OUTPUT_CONFIG['filename'],
        'encoding': OUTPUT_CONFIG['encoding'],
        'delimiter': OUTPUT_CONFIG['delimiter']
    }

    print(f"\n配置信息:")
    print(f"  样本数量: {config['sample_size']:,}")
    print(f"  批处理大小: {config['device_config']['batch_size']}")
    print(f"  分块大小: {config['chunk_size']:,}")

    # 初始化GPU生成器
    print("\n初始化GPU数据生成器...")
    start_init = time.time()

    try:
        generator = HeightWeightGeneratorGPU(config)
        init_time = time.time() - start_init
        print(f"初始化完成，耗时: {init_time:.2f} 秒")
    except Exception as e:
        print(f"GPU初始化失败: {e}")
        print("尝试使用CPU模式...")
        config['device_config']['use_cuda'] = False
        generator = HeightWeightGeneratorGPU(config)

    # 性能基准测试（可选）
    benchmark = input("\n是否运行性能基准测试? (y/N): ").lower() == 'y'
    if benchmark:
        generator.benchmark_performance([1000, 10000, 100000, 500000])

    # 生成数据
    print(f"\n开始生成 {config['sample_size']:,} 条数据...")
    start_generation = time.time()

    dataset = generator.generate_dataset_streaming(
        total_samples=config['sample_size'],
        chunk_size=config['chunk_size']
    )

    generation_time = time.time() - start_generation
    print(f"数据生成总耗时: {generation_time:.2f} 秒")

    # 转换为DataFrame
    print("\n转换为DataFrame...")
    start_conversion = time.time()
    df = generator.to_dataframe(dataset)
    conversion_time = time.time() - start_conversion
    print(f"转换耗时: {conversion_time:.2f} 秒")

    # 数据预览
    print_data_preview(df, n_rows=8)

    # 数据验证（使用CPU）
    print("\n进行数据验证...")
    start_validation = time.time()
    validator = DataValidator()
    validation_results = validator.validate_data(df)
    validator.print_validation_summary(validation_results)
    validation_time = time.time() - start_validation
    print(f"验证耗时: {validation_time:.2f} 秒")

    # 保存数据到data文件夹
    print(f"\n保存数据到 data/{config['output_filename']}...")

    # 确保data文件夹存在
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    # 更新文件路径
    data_filepath = data_dir / config['output_filename']
    config['output_filename'] = str(data_filepath)

    start_save = time.time()
    generator.save_to_csv(df)
    save_time = time.time() - start_save
    print(f"保存耗时: {save_time:.2f} 秒")

    # 导出统计信息到data文件夹
    print("\n导出统计信息...")
    stats_filepath = data_dir / 'data_statistics_gpu.json'
    export_statistics_gpu(df, str(stats_filepath))

    # 生成可视化图表（可选）
    generate_plots = input("\n是否生成可视化图表? (y/N): ").lower() == 'y'
    if generate_plots:
        print("生成可视化图表...")
        plots_dir = data_dir / 'plots'
        visualize_data(df, str(plots_dir))

    # 汇总信息
    print("\n" + "=" * 70)
    print("任务完成汇总")
    print("=" * 70)

    total_time = init_time + generation_time + conversion_time + validation_time + save_time

    print(f"总耗时: {total_time:.2f} 秒")
    print(f"平均速度: {config['sample_size'] / total_time:,.0f} 条/秒")
    print(f"生成数据: {config['sample_size']:,} 条")
    print(f"输出文件: {data_filepath}")

    if generator.device.type == 'cuda':
        memory_used = torch.cuda.max_memory_allocated() / 1e9
        print(f"GPU内存峰值: {memory_used:.2f} GB")

    print("=" * 70)


def benchmark_different_devices():
    """在不同设备上运行基准测试"""
    print("=" * 70)
    print("多设备基准测试")
    print("=" * 70)

    from src.utils import create_sample_config_gpu

    config = create_sample_config_gpu()
    config['sample_size'] = 1000000

    devices = []

    # 测试CPU
    devices.append(('cpu', 'CPU'))

    # 测试所有可用的GPU
    for i in range(torch.cuda.device_count()):
        devices.append((f'cuda:{i}', f'GPU {i}'))

    results = []

    for device_id, device_name in devices:
        print(f"\n在 {device_name} 上测试...")

        config['device_config']['device'] = device_id
        config['device_config']['use_cuda'] = device_id.startswith('cuda')

        generator = HeightWeightGeneratorGPU(config)

        start_time = time.time()
        dataset = generator.generate_dataset_streaming(total_samples=100000)
        generation_time = time.time() - start_time

        speed = 100000 / generation_time

        result = {
            'device': device_name,
            'time': generation_time,
            'speed': speed
        }

        if device_id.startswith('cuda'):
            result['memory'] = torch.cuda.max_memory_allocated() / 1e9

        results.append(result)

        print(f"  耗时: {generation_time:.2f} 秒")
        print(f"  速度: {speed:,.0f} 条/秒")

        # 清理
        del generator
        del dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("基准测试结果对比:")
    print("=" * 70)

    for result in results:
        print(f"{result['device']:10} - {result['time']:8.2f} 秒 "
              f"({result['speed']:12,.0f} 条/秒)")


def main_with_config(config: dict):
    """使用自定义配置运行主程序"""
    print("=" * 70)
    print("使用自定义配置运行")
    print("=" * 70)

    # 打印系统信息
    print_system_info()

    print(f"\n配置信息:")
    print(f"  样本数量: {config.get('sample_size', 1000000):,}")
    print(f"  批处理大小: {config.get('device_config', {}).get('batch_size', 1024)}")
    print(f"  分块大小: {config.get('chunk_size', 100000):,}")

    # 初始化GPU生成器
    print("\n初始化GPU数据生成器...")
    start_init = time.time()

    try:
        generator = HeightWeightGeneratorGPU(config)
        init_time = time.time() - start_init
        print(f"初始化完成，耗时: {init_time:.2f} 秒")
    except Exception as e:
        print(f"GPU初始化失败: {e}")
        print("尝试使用CPU模式...")
        config['device_config']['use_cuda'] = False
        generator = HeightWeightGeneratorGPU(config)

    # 生成数据
    sample_size = config.get('sample_size', 1000000)
    print(f"\n开始生成 {sample_size:,} 条数据...")
    start_generation = time.time()

    dataset = generator.generate_dataset_streaming(
        total_samples=sample_size,
        chunk_size=config.get('chunk_size', 100000)
    )

    generation_time = time.time() - start_generation
    print(f"数据生成总耗时: {generation_time:.2f} 秒")

    # 转换为DataFrame
    print("\n转换为DataFrame...")
    start_conversion = time.time()
    df = generator.to_dataframe(dataset)
    conversion_time = time.time() - start_conversion
    print(f"转换耗时: {conversion_time:.2f} 秒")

    # 数据预览
    print_data_preview(df, n_rows=8)

    # 数据验证（使用CPU）
    print("\n进行数据验证...")
    start_validation = time.time()
    validator = DataValidator()
    validation_results = validator.validate_data(df)
    validator.print_validation_summary(validation_results)
    validation_time = time.time() - start_validation
    print(f"验证耗时: {validation_time:.2f} 秒")

    # 保存数据到data文件夹
    print(f"\n保存数据到 data/...")

    # 确保data文件夹存在
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    # 获取输出文件名
    output_filename = config.get('output_filename', 'height_weight_data_gpu.csv')
    data_filepath = data_dir / output_filename

    start_save = time.time()
    generator.save_to_csv(df, str(data_filepath))
    save_time = time.time() - start_save
    print(f"保存耗时: {save_time:.2f} 秒")

    # 导出统计信息到data文件夹
    print("\n导出统计信息...")
    stats_filepath = data_dir / 'data_statistics_gpu.json'
    export_statistics_gpu(df, str(stats_filepath))

    # 生成可视化图表（可选）
    generate_plots = input("\n是否生成可视化图表? (y/N): ").lower() == 'y'
    if generate_plots:
        print("生成可视化图表...")
        plots_dir = data_dir / 'plots'
        visualize_data(df, str(plots_dir))

    # 汇总信息
    print("\n" + "=" * 70)
    print("任务完成汇总")
    print("=" * 70)

    total_time = init_time + generation_time + conversion_time + validation_time + save_time

    print(f"总耗时: {total_time:.2f} 秒")
    print(f"平均速度: {sample_size / total_time:,.0f} 条/秒")
    print(f"生成数据: {sample_size:,} 条")
    print(f"输出文件: {data_filepath}")

    if generator.device.type == 'cuda':
        memory_used = torch.cuda.max_memory_allocated() / 1e9
        print(f"GPU内存峰值: {memory_used:.2f} GB")

    print("=" * 70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='GPU加速的身高体重数据生成器')
    parser.add_argument('--benchmark', action='store_true', help='运行多设备基准测试')
    parser.add_argument('--samples', type=int, default=None, help='生成样本数量')
    parser.add_argument('--device', type=str, default=None, help='指定设备 (cpu/cuda:0等)')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')

    args = parser.parse_args()

    if args.benchmark:
        benchmark_different_devices()
    else:
        # 如果有自定义配置，则加载
        if args.config:
            from src.utils import load_config_gpu

            config = load_config_gpu(args.config)

            if args.samples:
                config['sample_size'] = args.samples
            if args.device:
                config['device_config']['device'] = args.device

            main_with_config(config)
        else:
            if args.samples:
                GENERATION_CONFIG['sample_size'] = args.samples
            if args.device:
                DEVICE_CONFIG['device'] = args.device

            main()