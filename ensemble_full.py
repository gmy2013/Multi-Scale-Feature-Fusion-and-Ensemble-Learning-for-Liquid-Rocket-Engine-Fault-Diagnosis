"""
多尺度特征融合 + 集成学习 - 完整实验版 (包含所有消融实验)
Multi-scale Feature Fusion with Advanced Ensemble - Complete Experiments
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers, Model
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import RFE
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

from config import *
from data_loader import load_all_data, preprocess_data, prepare_train_test_data

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


def extract_single_window_steady_features(X):
    """单窗口稳态特征 (用于对比)"""
    steady_start = int(X.shape[1] * 0.8)
    window_data = X[:, steady_start:, :]

    mean = np.mean(window_data, axis=1)
    std = np.std(window_data, axis=1)
    max_val = np.max(window_data, axis=1)
    min_val = np.min(window_data, axis=1)

    X_features = np.concatenate([mean, std, max_val, min_val], axis=1)
    X_features = np.nan_to_num(X_features, nan=0.0)
    return X_features


def extract_multi_scale_steady_features(X):
    """多尺度稳态特征提取"""
    seq_len = X.shape[1]

    windows = [
        (0.5, 1.0),
        (0.7, 1.0),
        (0.85, 1.0),
        (0.0, 1.0),
    ]

    features = []

    for start_ratio, end_ratio in windows:
        start = int(seq_len * start_ratio)
        end = int(seq_len * end_ratio)
        window_data = X[:, start:end, :]

        mean = np.mean(window_data, axis=1)
        std = np.std(window_data, axis=1)
        max_val = np.max(window_data, axis=1)
        min_val = np.min(window_data, axis=1)
        median = np.median(window_data, axis=1)

        from scipy.stats import kurtosis, skew
        kurt = kurtosis(window_data, axis=1)
        skewness = skew(window_data, axis=1)

        if window_data.shape[1] > 1:
            diff = np.diff(window_data, axis=1)
            mean_diff = np.mean(diff, axis=1)
            std_diff = np.std(diff, axis=1)
        else:
            mean_diff = np.zeros_like(mean)
            std_diff = np.zeros_like(std)

        features.extend([mean, std, max_val, min_val, median, kurt, skewness, mean_diff, std_diff])

    X_features = np.concatenate(features, axis=1)
    X_features = np.nan_to_num(X_features, nan=0.0)
    return X_features


def extract_temporal_features_only(X_train, y_train, X_val, y_val, X_test):
    """仅提取时序特征 (不加注意力)"""
    print("  构建时序特征提取器 (无注意力)...")

    if len(X_train) == 0:
        return (np.zeros((len(X_train), 32)),
                np.zeros((len(X_val), 32)),
                np.zeros((len(X_test), 32)), None)

    inputs = layers.Input(shape=(X_train.shape[1], X_train.shape[2]))

    conv1 = layers.Conv1D(32, kernel_size=3, padding='same', activation='relu')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.MaxPooling1D(pool_size=2)(conv1)

    conv2 = layers.Conv1D(32, kernel_size=7, padding='same', activation='relu')(inputs)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.MaxPooling1D(pool_size=2)(conv2)

    conv3 = layers.Conv1D(32, kernel_size=15, padding='same', activation='relu')(inputs)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.MaxPooling1D(pool_size=2)(conv3)

    concat = layers.Concatenate(axis=-1)([conv1, conv2, conv3])
    gap = layers.GlobalAveragePooling1D()(concat)

    x = layers.Dense(64, activation='relu')(gap)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.0005),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    X_combined = np.concatenate([X_train, X_val], axis=0)
    y_combined = np.concatenate([y_train, y_val], axis=0)

    callbacks = [keras.callbacks.EarlyStopping(monitor='loss', patience=15, restore_best_weights=True)]
    model.fit(X_combined, y_combined, epochs=80, batch_size=32, callbacks=callbacks, verbose=0)

    feature_model = Model(inputs=model.input, outputs=model.layers[-2].output)

    X_train_feat = np.nan_to_num(feature_model.predict(X_train, verbose=0), nan=0.0)
    X_val_feat = np.nan_to_num(feature_model.predict(X_val, verbose=0), nan=0.0)
    X_test_feat = np.nan_to_num(feature_model.predict(X_test, verbose=0), nan=0.0)

    print(f"  时序特征维度: {X_train_feat.shape[1]}")
    return X_train_feat, X_val_feat, X_test_feat, feature_model


def extract_enhanced_temporal_features(X_train, y_train, X_val, y_val, X_test):
    """增强时序特征 (含注意力 + BiLSTM)"""
    print("  构建增强时序特征提取器 (含注意力 + BiLSTM)...")

    if len(X_train) == 0:
        return (np.zeros((len(X_train), 32)),
                np.zeros((len(X_val), 32)),
                np.zeros((len(X_test), 32)), None)

    inputs = layers.Input(shape=(X_train.shape[1], X_train.shape[2]))

    conv1 = layers.Conv1D(32, kernel_size=3, padding='same', activation='relu')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.MaxPooling1D(pool_size=2)(conv1)

    conv2 = layers.Conv1D(32, kernel_size=7, padding='same', activation='relu')(inputs)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.MaxPooling1D(pool_size=2)(conv2)

    conv3 = layers.Conv1D(32, kernel_size=15, padding='same', activation='relu')(inputs)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.MaxPooling1D(pool_size=2)(conv3)

    concat = layers.Concatenate(axis=-1)([conv1, conv2, conv3])

    # 通道注意力
    se = layers.GlobalAveragePooling1D()(concat)
    se = layers.Dense(concat.shape[-1] // 4, activation='relu')(se)
    se = layers.Dense(concat.shape[-1], activation='sigmoid')(se)
    se = layers.Reshape((1, concat.shape[-1]))(se)
    attention = layers.Multiply()([concat, se])

    # BiLSTM
    bilstm = layers.Bidirectional(layers.LSTM(32, return_sequences=True))(attention)
    bilstm = layers.GlobalAveragePooling1D()(bilstm)

    lstm_out = layers.LSTM(32, return_sequences=False)(inputs)

    combined = layers.Concatenate()([bilstm, lstm_out])

    x = layers.Dense(64, activation='relu')(combined)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.0005),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    from sklearn.utils.class_weight import compute_class_weight
    y_combined = np.concatenate([y_train, y_val])
    class_weights = compute_class_weight('balanced', classes=np.unique(y_combined), y=y_combined)
    class_weight_dict = dict(enumerate(class_weights))

    X_combined = np.concatenate([X_train, X_val], axis=0)
    y_combined = np.concatenate([y_train, y_val], axis=0)

    print(f"  训练特征提取器: {X_combined.shape[0]} 样本")

    callbacks = [
        keras.callbacks.EarlyStopping(monitor='loss', patience=15, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5)
    ]

    model.fit(X_combined, y_combined, epochs=80, batch_size=32,
              class_weight=class_weight_dict, callbacks=callbacks, verbose=0)

    feature_model = Model(inputs=model.input, outputs=model.layers[-2].output)

    X_train_feat = np.nan_to_num(feature_model.predict(X_train, verbose=0), nan=0.0)
    X_val_feat = np.nan_to_num(feature_model.predict(X_val, verbose=0), nan=0.0)
    X_test_feat = np.nan_to_num(feature_model.predict(X_test, verbose=0), nan=0.0)

    print(f"  时序特征维度: {X_train_feat.shape[1]}")
    return X_train_feat, X_val_feat, X_test_feat, feature_model


def extract_enhanced_temporal_no_attn(X_train, y_train, X_val, y_val, X_test):
    """增强时序特征 (无注意力) - 用于消融"""
    print("  构建时序特征提取器 (无注意力)...")

    if len(X_train) == 0:
        return (np.zeros((len(X_train), 32)),
                np.zeros((len(X_val), 32)),
                np.zeros((len(X_test), 32)), None)

    inputs = layers.Input(shape=(X_train.shape[1], X_train.shape[2]))

    conv1 = layers.Conv1D(32, kernel_size=3, padding='same', activation='relu')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.MaxPooling1D(pool_size=2)(conv1)

    conv2 = layers.Conv1D(32, kernel_size=7, padding='same', activation='relu')(inputs)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.MaxPooling1D(pool_size=2)(conv2)

    conv3 = layers.Conv1D(32, kernel_size=15, padding='same', activation='relu')(inputs)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.MaxPooling1D(pool_size=2)(conv3)

    concat = layers.Concatenate(axis=-1)([conv1, conv2, conv3])
    bilstm = layers.Bidirectional(layers.LSTM(32, return_sequences=True))(concat)
    bilstm = layers.GlobalAveragePooling1D()(bilstm)

    lstm_out = layers.LSTM(32, return_sequences=False)(inputs)
    combined = layers.Concatenate()([bilstm, lstm_out])

    x = layers.Dense(64, activation='relu')(combined)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.0005),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    X_combined = np.concatenate([X_train, X_val], axis=0)
    y_combined = np.concatenate([y_train, y_val], axis=0)

    callbacks = [keras.callbacks.EarlyStopping(monitor='loss', patience=15, restore_best_weights=True)]
    model.fit(X_combined, y_combined, epochs=80, batch_size=32, callbacks=callbacks, verbose=0)

    feature_model = Model(inputs=model.input, outputs=model.layers[-2].output)

    X_train_feat = np.nan_to_num(feature_model.predict(X_train, verbose=0), nan=0.0)
    X_val_feat = np.nan_to_num(feature_model.predict(X_val, verbose=0), nan=0.0)
    X_test_feat = np.nan_to_num(feature_model.predict(X_test, verbose=0), nan=0.0)

    return X_train_feat, X_val_feat, X_test_feat, feature_model


def extract_enhanced_temporal_no_bilstm(X_train, y_train, X_val, y_val, X_test):
    """增强时序特征 (无BiLSTM) - 用于消融"""
    print("  构建时序特征提取器 (无BiLSTM)...")

    if len(X_train) == 0:
        return (np.zeros((len(X_train), 32)),
                np.zeros((len(X_val), 32)),
                np.zeros((len(X_test), 32)), None)

    inputs = layers.Input(shape=(X_train.shape[1], X_train.shape[2]))

    conv1 = layers.Conv1D(32, kernel_size=3, padding='same', activation='relu')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.MaxPooling1D(pool_size=2)(conv1)

    conv2 = layers.Conv1D(32, kernel_size=7, padding='same', activation='relu')(inputs)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.MaxPooling1D(pool_size=2)(conv2)

    conv3 = layers.Conv1D(32, kernel_size=15, padding='same', activation='relu')(inputs)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.MaxPooling1D(pool_size=2)(conv3)

    concat = layers.Concatenate(axis=-1)([conv1, conv2, conv3])

    se = layers.GlobalAveragePooling1D()(concat)
    se = layers.Dense(concat.shape[-1] // 4, activation='relu')(se)
    se = layers.Dense(concat.shape[-1], activation='sigmoid')(se)
    se = layers.Reshape((1, concat.shape[-1]))(se)
    attention = layers.Multiply()([concat, se])

    gap = layers.GlobalAveragePooling1D()(attention)
    lstm_out = layers.LSTM(32, return_sequences=False)(inputs)
    combined = layers.Concatenate()([gap, lstm_out])

    x = layers.Dense(64, activation='relu')(combined)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.0005),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    X_combined = np.concatenate([X_train, X_val], axis=0)
    y_combined = np.concatenate([y_train, y_val], axis=0)

    callbacks = [keras.callbacks.EarlyStopping(monitor='loss', patience=15, restore_best_weights=True)]
    model.fit(X_combined, y_combined, epochs=80, batch_size=32, callbacks=callbacks, verbose=0)

    feature_model = Model(inputs=model.input, outputs=model.layers[-2].output)

    X_train_feat = np.nan_to_num(feature_model.predict(X_train, verbose=0), nan=0.0)
    X_val_feat = np.nan_to_num(feature_model.predict(X_val, verbose=0), nan=0.0)
    X_test_feat = np.nan_to_num(feature_model.predict(X_test, verbose=0), nan=0.0)

    return X_train_feat, X_val_feat, X_test_feat, feature_model


def print_experiment_header(name):
    """打印实验标题"""
    print("\n" + "="*70)
    print(f"实验: {name}")
    print("="*70)


def print_results_table(results_dict):
    """打印结果汇总表"""
    print("\n" + "="*70)
    print("所有实验结果汇总")
    print("="*70)
    print(f"{'实验编号':<10} {'实验名称':<35} {'准确率':<15}")
    print("-"*70)

    for key, value in sorted(results_dict.items(), key=lambda x: x[1] if isinstance(x[1], float) else 0, reverse=True):
        if isinstance(value, float):
            print(f"{key:<10} {value*100:>10.2f}%")
        elif isinstance(value, dict):
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, float):
                    print(f"{key}-{sub_key:<7} {sub_value*100:>10.2f}%")


def run_optimized_experiment():
    """
    运行完整实验 - 包含所有消融实验
    """
    print("="*70)
    print("多尺度特征融合 + 集成学习 - 完整实验")
    print("包含: 基线对比 + 消融实验 + 效率测试")
    print("="*70)

    # 加载数据
    all_data, all_labels, _ = load_all_data(BASE_PATH)
    if len(all_data) == 0:
        print("错误: 没有加载到数据!")
        return {}

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_train_test_data(
        all_data, all_labels, use_steady=False
    )

    print(f"\n数据维度:")
    print(f"  训练集: {X_train.shape}")
    print(f"  验证集: {X_val.shape}")
    print(f"  测试集: {X_test.shape}")

    all_results = {}
    timing_results = {}

    # ============================================================
    # 实验1: 单窗口稳态特征 (传统方法)
    # ============================================================
    print_experiment_header("1. 单窗口稳态特征 (传统基线)")

    start_time = time.time()
    X_train_single = extract_single_window_steady_features(X_train)
    X_test_single = extract_single_window_steady_features(X_test)

    rf_single = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
                                        min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    rf_single.fit(X_train_single, y_train)
    acc_single = rf_single.score(X_test_single, y_test)
    timing_results['single_window'] = time.time() - start_time
    all_results['1_single_window'] = acc_single
    print(f"  准确率: {acc_single*100:.2f}%")
    print(f"  训练时间: {timing_results['single_window']:.2f}s")

    # ============================================================
    # 实验2: 多尺度稳态特征
    # ============================================================
    print_experiment_header("2. 多尺度稳态特征")

    start_time = time.time()
    X_train_steady = extract_multi_scale_steady_features(X_train)
    X_val_steady = extract_multi_scale_steady_features(X_val)
    X_test_steady = extract_multi_scale_steady_features(X_test)

    rf_steady = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
                                        min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    rf_steady.fit(X_train_steady, y_train)
    acc_steady = rf_steady.score(X_test_steady, y_test)
    timing_results['multi_scale_steady'] = time.time() - start_time
    all_results['2_multi_scale_steady'] = acc_steady
    print(f"  稳态特征维度: {X_train_steady.shape[1]}")
    print(f"  准确率: {acc_steady*100:.2f}%")
    print(f"  训练时间: {timing_results['multi_scale_steady']:.2f}s")

    # ============================================================
    # 实验3: 仅时序特征 (无注意力)
    # ============================================================
    print_experiment_header("3. 仅时序特征 (无注意力)")

    start_time = time.time()
    X_train_temp, X_val_temp, X_test_temp, _ = extract_temporal_features_only(
        X_train, y_train, X_val, y_val, X_test
    )

    rf_temp = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
                                      min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    rf_temp.fit(X_train_temp, y_train)
    acc_temp = rf_temp.score(X_test_temp, y_test)
    timing_results['temporal_only'] = time.time() - start_time
    all_results['3_temporal_only'] = acc_temp
    print(f"  准确率: {acc_temp*100:.2f}%")
    print(f"  训练时间: {timing_results['temporal_only']:.2f}s")

    # ============================================================
    # 实验4: 融合特征 (稳态 + 时序)
    # ============================================================
    print_experiment_header("4. 融合特征 (稳态 + 时序)")

    start_time = time.time()
    X_train_fused = np.concatenate([X_train_steady, X_train_temp], axis=1)
    X_val_fused = np.concatenate([X_val_steady, X_val_temp], axis=1)
    X_test_fused = np.concatenate([X_test_steady, X_test_temp], axis=1)

    X_train_fused = np.nan_to_num(X_train_fused, nan=0.0)
    X_val_fused = np.nan_to_num(X_val_fused, nan=0.0)
    X_test_fused = np.nan_to_num(X_test_fused, nan=0.0)

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_fused)
    X_val_scaled = scaler.transform(X_val_fused)
    X_test_scaled = scaler.transform(X_test_fused)

    rf_fused = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
                                       min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    rf_fused.fit(X_train_scaled, y_train)
    acc_fused = rf_fused.score(X_test_scaled, y_test)
    timing_results['fused'] = time.time() - start_time
    all_results['4_fused_features'] = acc_fused
    print(f"  融合特征维度: {X_train_fused.shape[1]}")
    print(f"  准确率: {acc_fused*100:.2f}%")
    print(f"  训练时间: {timing_results['fused']:.2f}s")

    # ============================================================
    # 实验5: 增强时序特征 (含注意力 + BiLSTM)
    # ============================================================
    print_experiment_header("5. 增强时序特征 (注意力 + BiLSTM)")

    start_time = time.time()
    X_train_enh, X_val_enh, X_test_enh, _ = extract_enhanced_temporal_features(
        X_train, y_train, X_val, y_val, X_test
    )

    rf_enh = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
                                     min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    rf_enh.fit(X_train_enh, y_train)
    acc_enh = rf_enh.score(X_test_enh, y_test)
    timing_results['enhanced_temporal'] = time.time() - start_time
    all_results['5_enhanced_temporal'] = acc_enh
    print(f"  准确率: {acc_enh*100:.2f}%")
    print(f"  训练时间: {timing_results['enhanced_temporal']:.2f}s")

    # ============================================================
    # 实验6: 增强融合特征 (多尺度稳态 + 增强时序)
    # ============================================================
    print_experiment_header("6. 增强融合特征 (多尺度稳态 + 增强时序)")

    start_time = time.time()
    X_train_fused_enh = np.concatenate([X_train_steady, X_train_enh], axis=1)
    X_val_fused_enh = np.concatenate([X_val_steady, X_val_enh], axis=1)
    X_test_fused_enh = np.concatenate([X_test_steady, X_test_enh], axis=1)

    X_train_fused_enh = np.nan_to_num(X_train_fused_enh, nan=0.0)
    X_val_fused_enh = np.nan_to_num(X_val_fused_enh, nan=0.0)
    X_test_fused_enh = np.nan_to_num(X_test_fused_enh, nan=0.0)

    scaler2 = RobustScaler()
    X_train_scaled_enh = scaler2.fit_transform(X_train_fused_enh)
    X_val_scaled_enh = scaler2.transform(X_val_fused_enh)
    X_test_scaled_enh = scaler2.transform(X_test_fused_enh)

    # RFE特征筛选
    n_features = min(45, X_train_scaled_enh.shape[1])
    rfe = RFE(RandomForestClassifier(n_estimators=50, random_state=SEED),
              n_features_to_select=n_features, step=5)
    X_train_selected = rfe.fit_transform(X_train_scaled_enh, y_train)
    X_val_selected = rfe.transform(X_val_scaled_enh)
    X_test_selected = rfe.transform(X_test_scaled_enh)

    rf_enh_fused = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
                                          min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    rf_enh_fused.fit(X_train_selected, y_train)
    acc_enh_fused = rf_enh_fused.score(X_test_selected, y_test)
    timing_results['enhanced_fused'] = time.time() - start_time
    all_results['6_enhanced_fused'] = acc_enh_fused
    print(f"  融合特征维度: {X_train_fused_enh.shape[1]}")
    print(f"  筛选后维度: {X_train_selected.shape[1]}")
    print(f"  准确率: {acc_enh_fused*100:.2f}%")
    print(f"  训练时间: {timing_results['enhanced_fused']:.2f}s")

    # ============================================================
    # 消融实验
    # ============================================================
    print("\n" + "="*70)
    print("消融实验 (Ablation Study)")
    print("="*70)

    # 消融7: 无注意力
    print_experiment_header("7. 消融: 无注意力 (No Attention)")
    X_train_no_attn, X_val_no_attn, X_test_no_attn, _ = extract_enhanced_temporal_no_attn(
        X_train, y_train, X_val, y_val, X_test
    )
    X_train_fused_no_attn = np.concatenate([X_train_steady, X_train_no_attn], axis=1)
    X_test_fused_no_attn = np.concatenate([X_test_steady, X_test_no_attn], axis=1)
    X_train_fused_no_attn = np.nan_to_num(X_train_fused_no_attn, nan=0.0)
    X_test_fused_no_attn = np.nan_to_num(X_test_fused_no_attn, nan=0.0)

    scaler_no_attn = RobustScaler()
    X_train_scaled_no_attn = scaler_no_attn.fit_transform(X_train_fused_no_attn)
    X_test_scaled_no_attn = scaler_no_attn.transform(X_test_fused_no_attn)

    rf_no_attn = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=SEED, n_jobs=-1)
    rf_no_attn.fit(X_train_scaled_no_attn, y_train)
    acc_no_attn = rf_no_attn.score(X_test_scaled_no_attn, y_test)
    all_results['7_no_attention'] = acc_no_attn
    print(f"  准确率: {acc_no_attn*100:.2f}%")

    # 消融8: 无BiLSTM
    print_experiment_header("8. 消融: 无BiLSTM (No BiLSTM)")
    X_train_no_bilstm, X_val_no_bilstm, X_test_no_bilstm, _ = extract_enhanced_temporal_no_bilstm(
        X_train, y_train, X_val, y_val, X_test
    )
    X_train_fused_no_bilstm = np.concatenate([X_train_steady, X_train_no_bilstm], axis=1)
    X_test_fused_no_bilstm = np.concatenate([X_test_steady, X_test_no_bilstm], axis=1)
    X_train_fused_no_bilstm = np.nan_to_num(X_train_fused_no_bilstm, nan=0.0)
    X_test_fused_no_bilstm = np.nan_to_num(X_test_fused_no_bilstm, nan=0.0)

    scaler_no_bilstm = RobustScaler()
    X_train_scaled_no_bilstm = scaler_no_bilstm.fit_transform(X_train_fused_no_bilstm)
    X_test_scaled_no_bilstm = scaler_no_bilstm.transform(X_test_fused_no_bilstm)

    rf_no_bilstm = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=SEED, n_jobs=-1)
    rf_no_bilstm.fit(X_train_scaled_no_bilstm, y_train)
    acc_no_bilstm = rf_no_bilstm.score(X_test_scaled_no_bilstm, y_test)
    all_results['8_no_bilstm'] = acc_no_bilstm
    print(f"  准确率: {acc_no_bilstm*100:.2f}%")

    # 消融9: 无RFE
    print_experiment_header("9. 消融: 无RFE特征筛选 (No RFE)")
    X_train_fused_no_rfe = np.concatenate([X_train_steady, X_train_enh], axis=1)
    X_test_fused_no_rfe = np.concatenate([X_test_steady, X_test_enh], axis=1)
    X_train_fused_no_rfe = np.nan_to_num(X_train_fused_no_rfe, nan=0.0)
    X_test_fused_no_rfe = np.nan_to_num(X_test_fused_no_rfe, nan=0.0)

    scaler_no_rfe = RobustScaler()
    X_train_scaled_no_rfe = scaler_no_rfe.fit_transform(X_train_fused_no_rfe)
    X_test_scaled_no_rfe = scaler_no_rfe.transform(X_test_fused_no_rfe)

    rf_no_rfe = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=SEED, n_jobs=-1)
    rf_no_rfe.fit(X_train_scaled_no_rfe, y_train)
    acc_no_rfe = rf_no_rfe.score(X_test_scaled_no_rfe, y_test)
    all_results['9_no_rfe'] = acc_no_rfe
    print(f"  准确率: {acc_no_rfe*100:.2f}%")

    # ============================================================
    # 实验10: 集成学习
    # ============================================================
    print_experiment_header("10. 集成学习 (RF + SVM + GB + KNN)")

    start_time = time.time()

    # 使用已筛选的特征
    clf1 = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_split=5, random_state=SEED, n_jobs=-1)
    clf2 = SVC(kernel='rbf', C=2.0, gamma='scale', probability=True, random_state=SEED)
    clf3 = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=SEED)
    clf4 = KNeighborsClassifier(n_neighbors=7, weights='distance')

    ensemble = VotingClassifier(
        estimators=[('rf', clf1), ('svm', clf2), ('gb', clf3), ('knn', clf4)],
        voting='soft',
        weights=[1.2, 1.0, 1.0, 0.8],
        n_jobs=-1
    )
    ensemble.fit(X_train_selected, y_train)
    acc_ensemble = ensemble.score(X_test_selected, y_test)
    timing_results['ensemble'] = time.time() - start_time
    all_results['10_ensemble'] = acc_ensemble
    print(f"  集成学习准确率: {acc_ensemble*100:.2f}%")
    print(f"  训练时间: {timing_results['ensemble']:.2f}s")

    # ============================================================
    # 实验11: 不同特征数量对比
    # ============================================================
    print_experiment_header("11. 不同特征数量对比")

    feature_counts = [20, 30, 40, 45, 50, 60, 80, 100]
    acc_vs_features = {}

    for n_feat in feature_counts:
        if n_feat <= X_train_scaled_enh.shape[1]:
            rfe_test = RFE(RandomForestClassifier(n_estimators=30, random_state=SEED),
                          n_features_to_select=n_feat, step=5)
            X_train_rfe = rfe_test.fit_transform(X_train_scaled_enh, y_train)
            X_test_rfe = rfe_test.transform(X_test_scaled_enh)

            rf_test = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=SEED, n_jobs=-1)
            rf_test.fit(X_train_rfe, y_train)
            acc_test = rf_test.score(X_test_rfe, y_test)
            acc_vs_features[n_feat] = acc_test
            all_results[f'11_features_{n_feat}'] = acc_test
            print(f"  特征数: {n_feat}, 准确率: {acc_test*100:.2f}%")

    # ============================================================
    # 实验12: 推理时间测试
    # ============================================================
    print_experiment_header("12. 推理时间测试")

    n_samples = [1, 10, 50, 100, 200]
    inference_times = {}

    for n in n_samples:
        X_sample = X_test_selected[:min(n, len(X_test_selected))]
        start_time = time.time()
        ensemble.predict(X_sample)
        elapsed = time.time() - start_time
        avg_time = elapsed / max(1, len(X_sample)) * 1000  # ms per sample
        inference_times[n] = avg_time
        print(f"  批量大小: {n}, 平均推理时间: {avg_time:.3f} ms/样本")

    # ============================================================
    # 实验13: 与论文原始结果对比
    # ============================================================
    print_experiment_header("13. 与论文原始结果对比")

    print("\n  论文原始结果 (Yuan et al., 2026):")
    print("    SVM: 68.33%")
    print("    LSTM: 86.88%")
    print("\n  本实验最佳结果:")
    best_key = max([(k, v) for k, v in all_results.items() if isinstance(v, float) and not k.startswith('11_')],
                   key=lambda x: x[1])
    print(f"    {best_key[0]}: {best_key[1]*100:.2f}%")
    print(f"\n  提升 (相对LSTM): {best_key[1]*100 - 86.88:.2f}%")

    # ============================================================
    # 最终结果汇总
    # ============================================================
    print_results_table(all_results)

    # ============================================================
    # 保存所有结果
    # ============================================================
    import pickle
    with open(f'{RESULT_DIR}/optimized_ensemble_results.pkl', 'wb') as f:
        pickle.dump({
            'all_results': all_results,
            'timing_results': timing_results,
            'feature_vs_accuracy': acc_vs_features,
            'inference_times': inference_times,
            'best_accuracy': max([v for v in all_results.values() if isinstance(v, float)]),
            'ensemble_accuracy': acc_ensemble,
            'steady_accuracy': acc_steady,
            'single_window_accuracy': acc_single,
            'confusion_matrix': confusion_matrix(y_test, ensemble.predict(X_test_selected)),
            'classification_report': classification_report(y_test, ensemble.predict(X_test_selected),
                                                           target_names=FAULT_NAMES, output_dict=True)
        }, f)

    print(f"\n所有结果已保存到: {RESULT_DIR}/optimized_ensemble_results.pkl")

    return all_results


if __name__ == "__main__":
    results = run_optimized_experiment()