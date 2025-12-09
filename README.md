# GPU加速的身高体重数据生成器

一个使用PyTorch和CUDA进行GPU加速的模拟身高体重数据生成工具，可高效生成百万级别的真实分布数据。

## 🚀 特性

- **GPU加速**: 使用PyTorch CUDA进行并行计算
- **高性能**: 可处理百万级数据，速度提升10-100倍
- **内存友好**: 支持流式处理和分块生成
- **灵活配置**: 支持自定义设备、批处理大小等参数
- **数据验证**: 完整的数据质量检查
- **可视化**: 自动生成数据分布图表
- **基准测试**: 支持多设备性能对比

## 📋 系统要求

### 硬件要求
- NVIDIA GPU (支持CUDA)
- 推荐显存: ≥ 2GB (用于百万级数据生成)

### 软件要求
- CUDA Toolkit 11.3+
- PyTorch with CUDA support
- Python 3.8+

## 🔧 安装

```bash
# 克隆项目
git clone <repository-url>
cd height_weight_generator_cuda

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 验证安装
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"


# 方法1：使用主程序
python main.py

# 方法2：使用便捷脚本（推荐）
python run.py

# 生成指定数量的数据
python run.py --samples 500000

# 指定设备
python run.py --device cuda:0