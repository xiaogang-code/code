"""
数据验证模块
"""
import pandas as pd
from typing import Dict, List, Tuple


class DataValidator:
    """数据验证器"""

    @staticmethod
    def validate_data(df: pd.DataFrame) -> Dict:
        """
        验证数据质量

        Returns:
            Dict: 验证结果
        """
        results = {
            'total_records': len(df),
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.to_dict(),
            'statistics': {},
            'warnings': []
        }

        # 检查缺失值
        if df.isnull().any().any():
            results['warnings'].append("发现缺失值")

        # 检查性别分布
        gender_dist = df['gender'].value_counts(normalize=True).to_dict()
        results['gender_distribution'] = gender_dist

        # 检查身高范围
        for gender in ['male', 'female']:
            gender_data = df[df['gender'] == gender]

            stats = {
                'count': len(gender_data),
                'height_mean': gender_data['height'].mean(),
                'height_std': gender_data['height'].std(),
                'weight_mean': gender_data['weight'].mean(),
                'weight_std': gender_data['weight'].std(),
                'bmi_mean': gender_data['bmi'].mean()
            }

            # 检查异常值
            height_min = gender_data['height'].min()
            height_max = gender_data['height'].max()

            if height_min < 100 or height_max > 250:
                results['warnings'].append(f"{gender}身高存在异常值: {height_min}-{height_max}")

            results['statistics'][gender] = stats

        # 验证BMI计算
        df['bmi_calculated'] = df['weight'] / ((df['height'] / 100) ** 2)
        bmi_diff = (df['bmi'] - df['bmi_calculated']).abs().max()

        if bmi_diff > 0.1:
            results['warnings'].append(f"BMI计算不一致，最大差异: {bmi_diff:.2f}")

        results['bmi_validation_diff'] = bmi_diff

        return results

    @staticmethod
    def print_validation_summary(validation_results: Dict):
        """打印验证摘要"""
        print("=" * 50)
        print("数据验证报告")
        print("=" * 50)

        print(f"\n总记录数: {validation_results['total_records']}")

        print(f"\n性别分布:")
        for gender, proportion in validation_results['gender_distribution'].items():
            print(f"  {gender}: {proportion:.1%}")

        print("\n统计信息:")
        for gender, stats in validation_results['statistics'].items():
            print(f"\n{gender.capitalize()}:")
            print(f"  样本数: {stats['count']}")
            print(f"  平均身高: {stats['height_mean']:.1f} cm")
            print(f"  平均体重: {stats['weight_mean']:.1f} kg")
            print(f"  平均BMI: {stats['bmi_mean']:.1f}")

        print(f"\n缺失值检查:")
        for col, missing in validation_results['missing_values'].items():
            print(f"  {col}: {missing} 个缺失值")

        if validation_results['warnings']:
            print(f"\n警告信息:")
            for warning in validation_results['warnings']:
                print(f"  ⚠ {warning}")
        else:
            print(f"\n✓ 数据验证通过，未发现严重问题")

        print("=" * 50)