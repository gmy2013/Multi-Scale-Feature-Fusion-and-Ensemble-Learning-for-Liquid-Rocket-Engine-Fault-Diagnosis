"""
数据加载和预处理模块 - 修复版
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from config import *


def load_all_data(base_path):
    """
    加载所有数据
    """
    all_data = []
    all_labels = []
    all_units = []

    fault_mapping = {
        'Ofu': 'part01', 'Ojet': 'part02', 'Op': 'part03',
        'Ov': 'part04', 'Rp': 'part05', 'Rv': 'part06',
        'Rxl': 'part07', 'ss': 'part08', 'Txl': 'part09',
        'Healthy': 'part10'
    }

    print("="*60)
    print("开始加载 XJTU-REF 数据集")
    print("="*60)

    for fault_idx, fault_type in enumerate(FAULT_NAMES):
        part_name = fault_mapping[fault_type]
        part_path = os.path.join(base_path, f'XTJU_REF.{part_name}', f'XTJU_REF.{part_name}')

        if fault_type == 'Healthy':
            fault_path = os.path.join(part_path, 'Healthy')
        else:
            fault_path = os.path.join(part_path, f'Fault Type—{fault_type}')

        if not os.path.exists(fault_path):
            print(f"警告: {fault_path} 不存在")
            continue

        for unit in CROSS_UNIT_UNITS:
            unit_path = os.path.join(fault_path, unit)
            if not os.path.exists(unit_path):
                continue

            file_count = 0
            for file_name in os.listdir(unit_path):
                if file_name.endswith('.xls') or file_name.endswith('.xlsx'):
                    file_path = os.path.join(unit_path, file_name)
                    try:
                        df = pd.read_excel(file_path)
                        data = df.values
                        all_data.append(data)
                        all_labels.append(fault_idx)
                        all_units.append(unit)
                        file_count += 1
                    except Exception as e:
                        print(f"读取失败: {file_name}, 错误: {e}")

            if file_count > 0:
                print(f"  {fault_type}/{unit}: {file_count} 个样本")

    print(f"\n总计加载: {len(all_data)} 个样本")
    return np.array(all_data, dtype=object), np.array(all_labels), np.array(all_units)


def preprocess_data(data_list, labels, target_len=SEQUENCE_LENGTH,
                    standardize=True, use_steady=False):
    """
    预处理数据
    - standardize: 是否标准化
    - use_steady: 是否提取稳态值
    """
    if len(data_list) == 0:
        return np.array([]), np.array([])

    X = []
    y = []

    for i, data in enumerate(data_list):
        # 截取或补齐到目标长度
        if data.shape[0] > target_len:
            data = data[:target_len, :]
        elif data.shape[0] < target_len:
            pad_width = ((0, target_len - data.shape[0]), (0, 0))
            data = np.pad(data, pad_width, mode='constant', constant_values=0)

        if use_steady:
            # 提取稳态值（最后20%的均值）
            steady_start = int(target_len * 0.8)
            data = data[steady_start:].mean(axis=0)

        X.append(data)
        y.append(labels[i])

    X = np.array(X)
    y = np.array(y)

    if standardize and len(X) > 0:
        if use_steady:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        else:
            # 对每个样本的每个特征标准化
            X_standardized = []
            for sample in X:
                scaler = StandardScaler()
                X_standardized.append(scaler.fit_transform(sample))
            X = np.array(X_standardized)

    return X, y


def get_data_by_unit(all_data, all_labels, all_units, units):
    """
    按机组筛选数据
    """
    mask = np.isin(all_units, units)
    return all_data[mask], all_labels[mask]


def prepare_train_test_data(all_data, all_labels,
                           use_steady=False,
                           test_size=TEST_SIZE,
                           use_val=True):
    """
    准备训练集和测试集
    """
    X, y = preprocess_data(all_data, all_labels, use_steady=use_steady)

    if len(X) == 0:
        return None, None, None, None, None, None

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )

    if use_val:
        # 从训练集划分验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=VAL_SIZE,
            random_state=SEED, stratify=y_train
        )
        return X_train, X_val, X_test, y_train, y_val, y_test
    else:
        return X_train, X_test, y_train, y_test


def prepare_cross_unit_data(all_data, all_labels, all_units,
                            train_units=['机组1'],
                            test_units=['机组2', '机组3']):
    """
    准备跨机组实验数据
    """
    X_train, y_train = get_data_by_unit(all_data, all_labels, all_units, train_units)
    X_test, y_test = get_data_by_unit(all_data, all_labels, all_units, test_units)

    if len(X_train) == 0 or len(X_test) == 0:
        print(f"警告: 数据不足，训练集: {len(X_train)}, 测试集: {len(X_test)}")
        return None, None, None, None, None, None

    # 使用全序列数据
    X_train, y_train = preprocess_data(X_train, y_train, use_steady=False)
    X_test, y_test = preprocess_data(X_test, y_test, use_steady=False)

    if len(X_train) == 0 or len(X_test) == 0:
        return None, None, None, None, None, None

    # 检查每个类别的样本数，确保至少有2个样本才能进行分层划分
    from collections import Counter
    class_counts = Counter(y_train)
    min_count = min(class_counts.values())

    if min_count < 2:
        print(f"警告: 训练集中某些类别样本太少 (最少: {min_count})，跳过分层划分")
        # 使用非分层划分
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=VAL_SIZE, random_state=SEED
        )
    else:
        # 使用分层划分
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=VAL_SIZE,
            random_state=SEED, stratify=y_train
        )

    return X_train, X_val, X_test, y_train, y_val, y_test


def prepare_cross_unit_data_simple(all_data, all_labels, all_units,
                                    train_units=['机组1'],
                                    test_units=['机组2', '机组3']):
    """
    准备跨机组实验数据 - 简化版，不使用分层划分
    """
    X_train, y_train = get_data_by_unit(all_data, all_labels, all_units, train_units)
    X_test, y_test = get_data_by_unit(all_data, all_labels, all_units, test_units)

    if len(X_train) == 0 or len(X_test) == 0:
        print(f"警告: 数据不足，训练集: {len(X_train)}, 测试集: {len(X_test)}")
        return None, None, None, None, None, None

    # 使用全序列数据
    X_train, y_train = preprocess_data(X_train, y_train, use_steady=False)
    X_test, y_test = preprocess_data(X_test, y_test, use_steady=False)

    if len(X_train) == 0 or len(X_test) == 0:
        return None, None, None, None, None, None

    # 简单随机划分，不使用分层
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=VAL_SIZE, random_state=SEED
    )

    return X_train, X_val, X_test, y_train, y_val, y_test