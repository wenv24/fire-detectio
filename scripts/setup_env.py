"""
环境搭建与验证脚本
运行: python scripts/setup_env.py
"""
import sys
import subprocess
from pathlib import Path

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BANNER = """
╔══════════════════════════════════════════════════╗
║         🔥 火情检测竞赛 - 环境搭建              ║
╚══════════════════════════════════════════════════╝
"""


def check_python():
    """检查 Python 版本"""
    version = sys.version_info
    print(f"[检查] Python 版本: {version.major}.{version.minor}.{version.micro}")
    if version >= (3, 10):
        print("  ✓ Python 版本满足要求 (≥3.10)")
        return True
    else:
        print("  ✗ 需要 Python ≥ 3.10，请升级")
        return False


def check_cuda():
    """检查 CUDA 可用性"""
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        print(f"[检查] PyTorch 版本: {torch.__version__}")
        print(f"[检查] CUDA 可用: {cuda_available}")

        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            device_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            print(f"  ✓ GPU: {device_name} ({device_mem:.1f} GB)")
            print(f"  ✓ CUDA 版本: {torch.version.cuda}")
            return True
        else:
            print("  ⚠ CUDA 不可用，将使用 CPU 训练（不推荐）")
            return False
    except ImportError:
        print("  ✗ PyTorch 未安装")
        print("  → 请运行: pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        return False


def check_packages():
    """检查关键依赖"""
    required = {
        "ultralytics": "YOLO 框架",
        "cv2": "OpenCV",
        "numpy": "NumPy",
        "matplotlib": "Matplotlib",
        "sklearn": "Scikit-learn",
        "pycocotools": "COCO 工具",
        "PIL": "Pillow",
        "tqdm": "进度条",
    }

    all_ok = True
    for pkg, desc in required.items():
        try:
            __import__(pkg)
            print(f"  ✓ {desc} ({pkg})")
        except ImportError:
            print(f"  ✗ {desc} ({pkg}) - 未安装")
            all_ok = False

    return all_ok


def check_data(data_dir: Path):
    """检查数据目录"""
    print(f"\n[检查] 数据目录: {data_dir}")

    if not data_dir.exists():
        print(f"  ✗ 目录不存在，请将数据放入 {data_dir}")
        return False

    images = list(data_dir.glob("**/*.jpg")) + list(data_dir.glob("**/*.png")) + list(data_dir.glob("**/*.jpeg"))
    annotations = list(data_dir.glob("**/*.json"))

    print(f"  图片数量: {len(images)}")
    print(f"  JSON 文件数量: {len(annotations)}")

    if len(images) == 0:
        print("  ⚠ 未找到图片文件 (.jpg/.png/.jpeg)")
    if len(annotations) == 0:
        print("  ⚠ 未找到 JSON 标注文件")

    # 检查典型文件结构
    print(f"\n  目录结构预览:")
    for item in sorted(data_dir.rglob("*"))[:30]:
        depth = len(item.relative_to(data_dir).parts)
        if item.is_file():
            size_kb = item.stat().st_size / 1024
            print(f"    {'  ' * depth}📄 {item.name} ({size_kb:.1f} KB)")
        else:
            print(f"    {'  ' * depth}📁 {item.name}/")

    return len(images) > 0


def create_env_summary():
    """生成环境摘要"""
    print(f"\n{'='*50}")
    print("环境搭建摘要")
    print(f"{'='*50}")

    checks = []
    checks.append(("Python ≥ 3.10", check_python()))

    try:
        import torch
        checks.append(("CUDA 可用", torch.cuda.is_available()))
    except ImportError:
        checks.append(("CUDA 可用", False))

    checks.append(("关键依赖", check_packages()))

    from config import DATA_DIR
    checks.append(("数据就绪", check_data(DATA_DIR)))

    print(f"\n{'='*50}")
    all_pass = all(v for _, v in checks)
    if all_pass:
        print("✅ 环境搭建完成，可以开始数据探索！")
    else:
        print("⚠️  部分检查未通过，请根据上述提示修复")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    print(BANNER)
    create_env_summary()
