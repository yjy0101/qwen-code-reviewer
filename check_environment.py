#!/usr/bin/env python3
"""
环境验证脚本 - 检查 GPU、CUDA 和依赖是否正确安装
适用于 RTX 5060 Ti (16GB) + Gemma 4 26B 微调项目
"""

import sys
import subprocess

def check_python_version():
    """检查 Python 版本"""
    print("=" * 60)
    print("Python 版本检查")
    print("=" * 60)
    version = sys.version_info
    print(f"Python 版本: {version.major}.{version.minor}.{version.micro}")
    if version.major == 3 and version.minor >= 10:
        print("✅ Python 版本符合要求 (>= 3.10)")
        return True
    else:
        print("❌ Python 版本过低，建议使用 Python 3.10+")
        return False

def check_cuda():
    """检查 CUDA 和 GPU"""
    print("\n" + "=" * 60)
    print("CUDA/GPU 检查")
    print("=" * 60)

    try:
        import torch
        print(f"PyTorch 版本: {torch.__version__}")
        print(f"CUDA 可用: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"CUDA 版本: {torch.version.cuda}")
            print(f"cuDNN 版本: {torch.backends.cudnn.version()}")
            print(f"GPU 数量: {torch.cuda.device_count()}")

            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"\nGPU {i}: {props.name}")
                print(f"  - 显存: {props.total_memory / 1024**3:.1f} GB")
                print(f"  - 计算能力: {props.major}.{props.minor}")
                print(f"  - 多处理器数量: {props.multi_processor_count}")

            # RTX 50 系列验证
            if "RTX 50" in torch.cuda.get_device_name(0):
                print("\n✅ 检测到 RTX 50 系列显卡")
                print("⚠️  请确保使用 PyTorch Nightly 版本以支持 CUDA 12.8")

            # 显存检查
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if vram >= 15:
                print(f"✅ 显存充足 ({vram:.1f} GB >= 15 GB)")
            else:
                print(f"⚠️  显存可能不足 ({vram:.1f} GB)，建议 16GB+")

            return True
        else:
            print("❌ CUDA 不可用，请检查驱动和 PyTorch 安装")
            return False

    except ImportError:
        print("❌ PyTorch 未安装")
        print("   安装命令: pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128")
        return False

def check_dependencies():
    """检查关键依赖"""
    print("\n" + "=" * 60)
    print("依赖包检查")
    print("=" * 60)

    dependencies = [
        ("transformers", "Hugging Face Transformers"),
        ("accelerate", "Accelerate"),
        ("peft", "PEFT (LoRA)"),
        ("trl", "TRL (Training)"),
        ("bitsandbytes", "BitsAndBytes (量化)"),
        ("datasets", "Datasets"),
        ("gradio", "Gradio (Demo)"),
        ("evaluate", "Evaluate"),
    ]

    all_ok = True
    for module, name in dependencies:
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "unknown")
            print(f"✅ {name}: {version}")
        except ImportError:
            print(f"❌ {name}: 未安装")
            all_ok = False

    return all_ok

def check_unsloth():
    """检查 Unsloth"""
    print("\n" + "=" * 60)
    print("Unsloth 检查")
    print("=" * 60)

    try:
        from unsloth import FastLanguageModel
        print("✅ Unsloth 已安装")
        return True
    except ImportError:
        print("❌ Unsloth 未安装")
        print("   安装命令: pip install \"unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git\"")
        return False

def check_huggingface_auth():
    """检查 Hugging Face 认证"""
    print("\n" + "=" * 60)
    print("Hugging Face 认证检查")
    print("=" * 60)

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        user = api.whoami()
        print(f"✅ 已登录 Hugging Face: {user['name']}")
        return True
    except Exception as e:
        print("❌ 未登录 Hugging Face")
        print("   登录命令: huggingface-cli login")
        print("   注意: Gemma 模型需要先在 https://huggingface.co/google 申请访问权限")
        return False

def quick_gpu_test():
    """快速 GPU 测试"""
    print("\n" + "=" * 60)
    print("GPU 快速测试")
    print("=" * 60)

    try:
        import torch

        # 创建测试张量
        x = torch.randn(1000, 1000, device="cuda")
        y = torch.randn(1000, 1000, device="cuda")

        # 矩阵乘法
        import time
        start = time.time()
        for _ in range(100):
            z = torch.mm(x, y)
        torch.cuda.synchronize()
        elapsed = time.time() - start

        print(f"✅ GPU 计算测试通过 (100次 1000x1000 矩阵乘法: {elapsed:.3f}s)")

        # 清理
        del x, y, z
        torch.cuda.empty_cache()

        return True
    except Exception as e:
        print(f"❌ GPU 计算测试失败: {e}")
        return False

def main():
    """主函数"""
    print("\n" + "🔍" * 30)
    print("Gemma 4 26B 微调环境检查工具")
    print("🔍" * 30 + "\n")

    results = {
        "Python 版本": check_python_version(),
        "CUDA/GPU": check_cuda(),
        "依赖包": check_dependencies(),
        "Unsloth": check_unsloth(),
        "HuggingFace 认证": check_huggingface_auth(),
        "GPU 计算": quick_gpu_test() if torch.cuda.is_available() else False,
    }

    print("\n" + "=" * 60)
    print("检查结果汇总")
    print("=" * 60)

    for name, passed in results.items():
        status = "✅" if passed else "❌"
        print(f"{status} {name}")

    all_passed = all(results.values())
    if all_passed:
        print("\n🎉 所有检查通过！可以开始微调项目。")
    else:
        print("\n⚠️  部分检查未通过，请根据上述提示进行修复。")

    return all_passed

if __name__ == "__main__":
    # 延迟导入 torch 以便在未安装时给出友好提示
    try:
        import torch
    except ImportError:
        print("❌ PyTorch 未安装，请先安装 PyTorch")
        print("   pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128")
        sys.exit(1)

    success = main()
    sys.exit(0 if success else 1)
