"""
便捷运行脚本
"""
import subprocess
import sys
import os
from pathlib import Path


def run_generator(samples=None, device=None, config=None):
    """运行数据生成器"""
    cmd = [sys.executable, "main.py"]

    if samples:
        cmd.extend(["--samples", str(samples)])

    if device:
        cmd.extend(["--device", device])

    if config:
        cmd.extend(["--config", config])

    print(f"运行命令: {' '.join(cmd)}")
    subprocess.run(cmd)


def run_benchmark():
    """运行基准测试"""
    cmd = [sys.executable, "main.py", "--benchmark"]
    print(f"运行基准测试: {' '.join(cmd)}")
    subprocess.run(cmd)


def check_data_folder():
    """检查data文件夹"""
    data_dir = Path("data")
    if data_dir.exists():
        print("data文件夹内容:")
        for item in data_dir.iterdir():
            if item.is_file():
                size = item.stat().st_size
                print(f"  📄 {item.name} ({size:,} bytes)")
            elif item.is_dir():
                count = sum(1 for _ in item.iterdir())
                print(f"  📁 {item.name}/ ({count} 个项目)")
    else:
        print("data文件夹不存在，将自动创建...")
        data_dir.mkdir(exist_ok=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='数据生成器运行脚本')
    parser.add_argument('--samples', type=int, default=1000000, help='生成样本数量')
    parser.add_argument('--device', type=str, default=None, help='指定设备')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--benchmark', action='store_true', help='运行基准测试')
    parser.add_argument('--check', action='store_true', help='检查data文件夹')
    parser.add_argument('--init', action='store_true', help='初始化项目')

    args = parser.parse_args()

    if args.init:
        # 运行初始化脚本
        from init_project import init_project

        init_project()

    elif args.check:
        check_data_folder()

    elif args.benchmark:
        run_benchmark()

    else:
        run_generator(
            samples=args.samples,
            device=args.device,
            config=args.config
        )