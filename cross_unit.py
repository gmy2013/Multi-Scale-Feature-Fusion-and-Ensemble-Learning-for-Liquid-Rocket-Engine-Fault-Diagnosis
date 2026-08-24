"""
跨机组泛化实验 - 修复版
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from config import *
from data_loader import load_all_data, prepare_cross_unit_data_simple
from train_eval import run_experiment
from utils import plot_cross_unit_results, save_results


def run_cross_unit_experiments():
    """
    运行跨机组实验
    """
    print("\n" + "="*60)
    print("实验2: 跨机组泛化实验")
    print("="*60)

    # 加载数据
    all_data, all_labels, all_units = load_all_data(BASE_PATH)

    if len(all_data) == 0:
        print("错误: 没有加载到任何数据，请检查路径！")
        return {}

    # 机组组合 - 只使用单个机组对单个机组的测试
    unit_combinations = [
        (['机组1'], ['机组2']),
        (['机组1'], ['机组3']),
        (['机组2'], ['机组3']),
    ]

    # 选择的模型
    models_to_test = ['LSTM', 'SVM']

    all_results = {}

    for train_units, test_units in unit_combinations:
        experiment_name = f"{train_units[0]}→{test_units[0]}"
        print(f"\n{'='*50}")
        print(f"训练机组: {train_units} -> 测试机组: {test_units}")
        print(f"{'='*50}")

        # 准备数据 - 使用简化版
        result = prepare_cross_unit_data_simple(
            all_data, all_labels, all_units, train_units, test_units
        )

        if result is None:
            print(f"跳过: 数据不足")
            continue

        X_train, X_val, X_test, y_train, y_val, y_test = result

        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
        print(f"训练集类别分布: {np.unique(y_train, return_counts=True)}")

        results = {}
        input_shape = (X_train.shape[1], X_train.shape[2])

        for model_name in models_to_test:
            try:
                if model_name in ['SVM', 'RF', 'KNN']:
                    # 对SVM使用稳态值
                    from data_loader import preprocess_data
                    X_train_steady, _ = preprocess_data(X_train, y_train, use_steady=True)
                    X_val_steady, _ = preprocess_data(X_val, y_val, use_steady=True)
                    X_test_steady, _ = preprocess_data(X_test, y_test, use_steady=True)

                    result_exp = run_experiment(
                        model_name, X_train_steady, X_val_steady, X_test_steady,
                        y_train, y_val, y_test,
                        X_train_steady.shape[1], NUM_CLASSES
                    )
                else:
                    result_exp = run_experiment(
                        model_name, X_train, X_val, X_test,
                        y_train, y_val, y_test,
                        input_shape, NUM_CLASSES
                    )
                results[model_name] = result_exp
            except Exception as e:
                print(f"错误: {model_name} 实验失败: {e}")

        all_results[experiment_name] = results

        # 打印结果
        print(f"\n{experiment_name} 结果:")
        for name, res in results.items():
            print(f"  {name}: {res['accuracy']*100:.2f}%")

    # 保存结果
    if all_results:
        save_results(all_results, 'cross_unit_experiments')
        plot_cross_unit_results(all_results, save_path=f'{RESULT_DIR}/cross_unit_summary.png')
    else:
        print("没有成功的跨机组实验")

    return all_results


if __name__ == "__main__":
    results = run_cross_unit_experiments()