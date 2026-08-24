"""
读取并输出 optimized_ensemble_results.pkl 的完整结果
"""

import pickle
import numpy as np
import pandas as pd
from config import FAULT_NAMES


def load_and_print_ensemble_results():
    """
    读取并打印 optimized_ensemble_results.pkl 的完整内容
    """
    print("="*80)
    print("读取 optimized_ensemble_results.pkl")
    print("="*80)

    # 加载结果
    try:
        with open('./results/optimized_ensemble_results.pkl', 'rb') as f:
            results = pickle.load(f)
    except FileNotFoundError:
        try:
            with open('results/optimized_ensemble_results.pkl', 'rb') as f:
                results = pickle.load(f)
        except FileNotFoundError:
            print("错误: 找不到 optimized_ensemble_results.pkl 文件")
            print("请先运行 feature_fusion_ensemble.py")
            return None

    print(f"\n成功加载结果")
    print("="*80)

    # ==================== 1. 总体准确率 ====================
    print("\n" + "="*80)
    print("1. 总体准确率")
    print("="*80)

    # 检查结果结构
    if isinstance(results, dict):
        for key, value in results.items():
            if isinstance(value, float) or isinstance(value, np.float64):
                print(f"  {key}: {value*100:.2f}%")
            elif isinstance(value, dict):
                print(f"\n  {key}:")
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, float) or isinstance(sub_value, np.float64):
                        print(f"    {sub_key}: {sub_value*100:.2f}%")
                    else:
                        print(f"    {sub_key}: {sub_value}")
            else:
                print(f"  {key}: {value}")

    # ==================== 2. 按模型汇总 ====================
    print("\n" + "="*80)
    print("2. 各模型准确率汇总")
    print("="*80)

    # 提取所有模型准确率
    model_accuracies = {}
    if isinstance(results, dict):
        for key, value in results.items():
            if isinstance(value, float) or isinstance(value, np.float64):
                model_accuracies[key] = value
            elif isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, float) or isinstance(sub_value, np.float64):
                        model_accuracies[f"{key}_{sub_key}"] = sub_value

    if model_accuracies:
        # 按准确率排序
        sorted_acc = sorted(model_accuracies.items(), key=lambda x: x[1], reverse=True)
        print("\n| 模型 | 准确率 |")
        print("|------|--------|")
        for name, acc in sorted_acc:
            print(f"| {name} | {acc*100:.2f}% |")
    else:
        print("  无法解析模型准确率")

    # ==================== 3. 检查是否有分类报告 ====================
    print("\n" + "="*80)
    print("3. 分类报告 (如果存在)")
    print("="*80)

    if isinstance(results, dict) and 'classification_report' in results:
        print(results['classification_report'])
    else:
        print("  分类报告不在结果文件中")

    # ==================== 4. 检查是否有混淆矩阵 ====================
    print("\n" + "="*80)
    print("4. 混淆矩阵 (如果存在)")
    print("="*80)

    if isinstance(results, dict) and 'confusion_matrix' in results:
        cm = results['confusion_matrix']
        print("\n  混淆矩阵形状:", cm.shape)
        print("\n  " + "  ".join([name[:4] for name in FAULT_NAMES]))
        for i, name in enumerate(FAULT_NAMES):
            row = "  ".join([f"{cm[i, j]:3d}" for j in range(len(FAULT_NAMES))])
            print(f"{name[:4]}  {row}")
    else:
        print("  混淆矩阵不在结果文件中")

    # ==================== 5. 关键结论 ====================
    print("\n" + "="*80)
    print("5. 关键结论")
    print("="*80)

    if 'accuracy' in results:
        print(f"\n  最佳准确率: {results['accuracy']*100:.2f}%")
    elif 'ensemble_accuracy' in results:
        print(f"\n  集成学习准确率: {results['ensemble_accuracy']*100:.2f}%")
    else:
        # 找最高准确率
        max_acc = 0
        max_name = ""
        for key, value in results.items():
            if isinstance(value, float) or isinstance(value, np.float64):
                if value > max_acc:
                    max_acc = value
                    max_name = key
        if max_acc > 0:
            print(f"\n  最高准确率: {max_name} = {max_acc*100:.2f}%")

    return results


def print_summary_table(results):
    """
    打印论文用汇总表格
    """
    print("\n" + "="*80)
    print("论文用: 实验结果汇总表")
    print("="*80)

    if isinstance(results, dict):
        print("\n| 方法 | 准确率 (%) |")
        print("|------|-----------|")
        for key, value in results.items():
            if isinstance(value, float) or isinstance(value, np.float64):
                print(f"| {key} | {value*100:.2f} |")
            elif isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, float) or isinstance(sub_value, np.float64):
                        print(f"| {key} - {sub_key} | {sub_value*100:.2f} |")


if __name__ == "__main__":
    results = load_and_print_ensemble_results()

    if results:
        print_summary_table(results)

        print("\n" + "="*80)
        print("输出完成！")
        print("="*80)