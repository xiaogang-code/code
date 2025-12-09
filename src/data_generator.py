"""
GPU加速的身高体重数据生成器
使用PyTorch进行并行计算
"""
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import time
from tqdm import tqdm
import warnings
import os
from pathlib import Path


@dataclass
class PersonData:
    """个人数据类"""
    gender: str
    height: float
    weight: float
    bmi: float

    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            'gender': self.gender,
            'height': round(self.height, 1),
            'weight': round(self.weight, 1),
            'bmi': round(self.bmi, 1)
        }


class HeightWeightGeneratorGPU:
    """GPU加速的身高体重数据生成器"""

    def __init__(self, config: Dict, device: str = None):
        """
        初始化GPU生成器

        Args:
            config: 配置字典
            device: 指定设备，如 'cuda:0', 'cpu'
        """
        self.config = config
        self.device_config = config.get('device_config', {})

        # 设置设备
        self.device = self._setup_device(device)
        self.dtype = self.device_config.get('dtype', torch.float32)

        # 设置随机种子
        self.set_random_seed()

        # 预计算参数
        self._precompute_params()

        print(f"初始化完成，使用设备: {self.device}")
        if self.device.type == 'cuda':
            print(f"GPU信息: {torch.cuda.get_device_name(0)}")
            print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    def _setup_device(self, device: str = None) -> torch.device:
        """设置计算设备"""
        if device is None:
            # 从配置获取设备，如果没有则根据可用性选择
            config_device = self.device_config.get('device', None)
            if config_device:
                device = config_device
            else:
                device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

        use_cuda = self.device_config.get('use_cuda', True)

        if use_cuda and torch.cuda.is_available():
            device = torch.device(device)
            # 清空GPU缓存
            torch.cuda.empty_cache()
        else:
            device = torch.device('cpu')
            warnings.warn("CUDA不可用，回退到CPU模式")

        return device

    def _precompute_params(self):
        """预计算并转换为张量参数"""
        # 性别分布
        self.gender_probs = torch.tensor(
            list(self.config['gender_distribution'].values()),
            device=self.device,
            dtype=self.dtype
        )
        self.gender_labels = list(self.config['gender_distribution'].keys())

        # 身高参数
        self.height_means = torch.tensor(
            [self.config['height_params'][g]['mean'] for g in self.gender_labels],
            device=self.device,
            dtype=self.dtype
        )
        self.height_stds = torch.tensor(
            [self.config['height_params'][g]['std'] for g in self.gender_labels],
            device=self.device,
            dtype=self.dtype
        )
        self.height_mins = torch.tensor(
            [self.config['height_params'][g]['min'] for g in self.gender_labels],
            device=self.device,
            dtype=self.dtype
        )
        self.height_maxs = torch.tensor(
            [self.config['height_params'][g]['max'] for g in self.gender_labels],
            device=self.device,
            dtype=self.dtype
        )

        # BMI参数
        self.bmi_means = torch.tensor(
            [self.config['bmi_params'][g]['mean'] for g in self.gender_labels],
            device=self.device,
            dtype=self.dtype
        )
        self.bmi_stds = torch.tensor(
            [self.config['bmi_params'][g]['std'] for g in self.gender_labels],
            device=self.device,
            dtype=self.dtype
        )
        self.bmi_mins = torch.tensor(
            [self.config['bmi_params'][g]['min'] for g in self.gender_labels],
            device=self.device,
            dtype=self.dtype
        )
        self.bmi_maxs = torch.tensor(
            [self.config['bmi_params'][g]['max'] for g in self.gender_labels],
            device=self.device,
            dtype=self.dtype
        )

    def set_random_seed(self, seed: Optional[int] = None):
        """设置随机种子"""
        if seed is None:
            seed = self.config.get('random_seed', 42)

        torch.manual_seed(seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        # 确保可重现性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _generate_genders_batch(self, n_samples: int) -> torch.Tensor:
        """批量生成性别"""
        # 使用多项分布生成性别
        gender_indices = torch.multinomial(
            self.gender_probs,
            n_samples,
            replacement=True
        ).to(self.device)
        return gender_indices

    def generate_batch(self, batch_size: int) -> Dict[str, Union[List, np.ndarray]]:
        """
        批量生成数据

        Args:
            batch_size: 批大小

        Returns:
            Dict: 包含所有数据的字典
        """
        # 生成性别索引
        gender_indices = self._generate_genders_batch(batch_size)

        # 根据性别索引获取对应的参数
        height_means_batch = self.height_means[gender_indices]
        height_stds_batch = self.height_stds[gender_indices]
        height_mins_batch = self.height_mins[gender_indices]
        height_maxs_batch = self.height_maxs[gender_indices]

        bmi_means_batch = self.bmi_means[gender_indices]
        bmi_stds_batch = self.bmi_stds[gender_indices]
        bmi_mins_batch = self.bmi_mins[gender_indices]
        bmi_maxs_batch = self.bmi_maxs[gender_indices]

        # 生成身高（截断正态分布）
        heights = torch.normal(height_means_batch, height_stds_batch)
        heights = torch.clamp(heights, height_mins_batch, height_maxs_batch)

        # 生成BMI（截断正态分布）
        bmis = torch.normal(bmi_means_batch, bmi_stds_batch)
        bmis = torch.clamp(bmis, bmi_mins_batch, bmi_maxs_batch)

        # 计算体重
        heights_m = heights / 100.0  # 转换为米
        weights = bmis * (heights_m ** 2)

        # 获取性别标签
        genders = [self.gender_labels[idx] for idx in gender_indices.cpu().numpy()]

        return {
            'genders': genders,
            'heights': heights.cpu().numpy(),
            'weights': weights.cpu().numpy(),
            'bmis': bmis.cpu().numpy()
        }

    def generate_dataset_streaming(self, total_samples: int = None,
                                   chunk_size: int = None) -> List[PersonData]:
        """
        流式生成大数据集（内存友好）

        Args:
            total_samples: 总样本数
            chunk_size: 每块大小

        Returns:
            List[PersonData]: 数据集
        """
        if total_samples is None:
            total_samples = self.config.get('sample_size', 1000000)

        if chunk_size is None:
            chunk_size = self.config.get('chunk_size', 100000)

        dataset = []
        n_chunks = (total_samples + chunk_size - 1) // chunk_size

        print(f"开始生成 {total_samples:,} 条数据，分 {n_chunks} 块处理...")

        # 预热GPU（如果是第一次运行）
        if self.device.type == 'cuda':
            self._warmup_gpu()

        start_time = time.time()

        with tqdm(total=total_samples, desc="生成数据", unit="条") as pbar:
            for chunk in range(n_chunks):
                current_chunk_size = min(chunk_size, total_samples - chunk * chunk_size)

                # 生成当前块的数据
                batch_data = self.generate_batch(current_chunk_size)

                # 转换为PersonData对象
                for i in range(current_chunk_size):
                    person = PersonData(
                        gender=batch_data['genders'][i],
                        height=float(batch_data['heights'][i]),
                        weight=float(batch_data['weights'][i]),
                        bmi=float(batch_data['bmis'][i])
                    )
                    dataset.append(person)

                pbar.update(current_chunk_size)

                # 定期清理GPU缓存（针对大数据集）
                if self.device.type == 'cuda' and chunk % 10 == 9:
                    torch.cuda.empty_cache()

        end_time = time.time()
        elapsed_time = end_time - start_time

        print(f"\n数据生成完成！")
        print(f"总耗时: {elapsed_time:.2f} 秒")
        print(f"生成速度: {total_samples / elapsed_time:,.0f} 条/秒")

        if self.device.type == 'cuda':
            print(f"GPU内存使用: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

        return dataset

    def _warmup_gpu(self):
        """GPU预热"""
        print("预热GPU...")
        warmup_batch = self.generate_batch(1024)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()  # 等待所有GPU操作完成

    def to_dataframe(self, dataset: List[PersonData]) -> pd.DataFrame:
        """将数据集转换为DataFrame"""
        # 使用列表推导式提高效率
        data_dicts = [person.to_dict() for person in dataset]
        df = pd.DataFrame(data_dicts)

        # 使用向量化操作添加BMI分类
        df['bmi_category'] = pd.cut(
            df['bmi'],
            bins=[-float('inf'), 18.5, 25, 30, float('inf')],
            labels=['Underweight', 'Normal', 'Overweight', 'Obese']
        )

        return df

    def save_to_csv(self, df: pd.DataFrame, filename: str = None):
        """保存数据到CSV文件"""
        if filename is None:
            filename = self.config.get('output_filename', 'height_weight_data_gpu.csv')

        # 确保目录存在
        filepath = Path(filename)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # 使用高效的分块保存（针对大数据集）
        if len(df) > 1000000:
            print(f"大数据集，分块保存到 {filename}...")
            df.to_csv(filename, index=False,
                      encoding=self.config.get('encoding', 'utf-8'),
                      sep=self.config.get('delimiter', ','),
                      chunksize=100000)
        else:
            df.to_csv(filename, index=False,
                      encoding=self.config.get('encoding', 'utf-8'),
                      sep=self.config.get('delimiter', ','))

        print(f"数据已保存到 {filename}")
        print(f"文件大小: {len(df):,} 条记录")

        # 显示文件统计信息
        file_size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"磁盘占用: {file_size_mb:.2f} MB")

    def benchmark_performance(self, sizes: List[int] = None):
        """
        性能基准测试

        Args:
            sizes: 测试的样本大小列表
        """
        if sizes is None:
            sizes = [1000, 10000, 100000, 1000000]

        print("=" * 60)
        print("GPU性能基准测试")
        print("=" * 60)

        results = []

        for size in sizes:
            print(f"\n测试样本数: {size:,}")

            # 预热
            if self.device.type == 'cuda':
                self._warmup_gpu()

            # 测试
            start_time = time.time()
            batch_data = self.generate_batch(size)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()  # 确保GPU操作完成
            end_time = time.time()

            elapsed = end_time - start_time
            speed = size / elapsed

            results.append({
                'sample_size': size,
                'time_seconds': elapsed,
                'speed_samples_per_sec': speed
            })

            print(f"耗时: {elapsed:.4f} 秒")
            print(f"速度: {speed:,.0f} 条/秒")

            if self.device.type == 'cuda':
                memory_used = torch.cuda.max_memory_allocated() / 1e9
                print(f"GPU内存峰值: {memory_used:.3f} GB")
                torch.cuda.reset_peak_memory_stats()

        print("\n" + "=" * 60)
        print("基准测试结果汇总:")
        print("=" * 60)

        for result in results:
            print(f"{result['sample_size']:12,} 条: {result['time_seconds']:8.4f} 秒 "
                  f"({result['speed_samples_per_sec']:12,.0f} 条/秒)")

        return results


def calculate_weight_from_bmi(height: float, bmi: float) -> float:
    """根据身高和BMI计算体重（工具函数）"""
    height_m = height / 100  # 转换为米
    weight = bmi * (height_m ** 2)
    return weight