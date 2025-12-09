"""
项目初始化脚本
创建必要的文件夹结构
"""
import os
from pathlib import Path


def init_project():
    """初始化项目文件夹结构"""
    # 项目根目录
    root = Path(__file__).parent

    # 需要创建的文件夹列表
    folders = [
        'data',  # 数据文件夹
        'data/plots',  # 可视化图表文件夹
        'config',  # 配置文件文件夹
        'src',  # 源代码文件夹
        'tests',  # 测试文件夹
        'logs',  # 日志文件夹
        'exports',  # 导出文件夹
    ]

    print("正在初始化项目文件夹结构...")

    for folder in folders:
        folder_path = root / folder
        folder_path.mkdir(parents=True, exist_ok=True)
        print(f"  创建文件夹: {folder}")

    # 创建示例数据文件夹（可选）
    sample_data_dir = root / 'data' / 'samples'
    sample_data_dir.mkdir(parents=True, exist_ok=True)
    print(f"  创建文件夹: data/samples")

    # 创建README文件（如果不存在）
    readme_path = root / 'README.md'
    if not readme_path.exists():
        with open(readme_path, 'w', encoding='utf-8') as f:
            f.write("# GPU加速的身高体重数据生成器\n\n")
            f.write("## 项目结构\n")
            f.write("```\n")
            for folder in folders:
                f.write(f"{folder}/\n")
            f.write("main.py              # 主程序\n")
            f.write("requirements.txt     # 依赖包\n")
            f.write("README.md            # 说明文档\n")
            f.write("```\n")
        print(f"  创建文件: README.md")

    print("\n项目初始化完成！")
    print("运行以下命令安装依赖：")
    print("  pip install -r requirements.txt")
    print("\n运行以下命令生成数据：")
    print("  python main.py")


if __name__ == "__main__":
    init_project()