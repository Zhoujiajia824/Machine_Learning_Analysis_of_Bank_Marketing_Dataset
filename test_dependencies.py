#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
依赖测试脚本
验证项目所需的所有库是否已正确安装
"""

import sys

def check_dependency(module_name, package_name=None):
    """检查指定模块是否可用"""
    if package_name is None:
        package_name = module_name

    try:
        __import__(module_name)
        print(f"[OK] {package_name} 已安装")
        return True
    except ImportError:
        print(f"[ERROR] {package_name} 未安装")
        print(f"   请运行: pip install {package_name}")
        return False

def main():
    print("=" * 60)
    print("银行营销分析项目依赖检查")
    print("=" * 60)

    # 必需依赖
    required_deps = [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("sklearn", "scikit-learn"),
    ]

    # 可选依赖
    optional_deps = [
        ("imblearn", "imbalanced-learn"),
    ]

    print("\n[必需依赖检查]:")
    print("-" * 40)
    required_ok = True
    for module, package in required_deps:
        if not check_dependency(module, package):
            required_ok = False

    print("\n[可选依赖检查]:")
    print("-" * 40)
    for module, package in optional_deps:
        check_dependency(module, package)

    print("\n" + "=" * 60)
    if required_ok:
        print("[成功] 所有必需依赖已安装!")
        print("       可以运行: python bank_marketing_analysis.py")
    else:
        print("[警告] 部分必需依赖未安装")
        print("       请运行: pip install -r requirements.txt")
        print("       然后重新运行此检查")

    # 检查Python版本
    print(f"\n[Python版本]: {sys.version.split()[0]}")
    if sys.version_info >= (3, 7):
        print("[OK] Python版本符合要求 (3.7+)")
    else:
        print("[WARNING] Python版本可能过低，建议升级到3.7+")

    print("=" * 60)

if __name__ == "__main__":
    main()