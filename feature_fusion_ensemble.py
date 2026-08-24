"""
多尺度特征融合 + 集成学习 - 全面优化版 (NaN修复)
Multi-scale Feature Fusion with Advanced Ensemble
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers, Model
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from config import *
from data_loader import load_all_data, preprocess_data, prepare_train_test_data

# 尝试导入XGBoost和LightGBM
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


def extract_multi_scale_steady_features(X):
    """
    多尺度稳态特征提取
    在不同时间窗口上提取统计量
    """
    seq_len = X.shape[1]
    n_features = X.shape[2]

    # 定义不同窗口
    windows = [
        (0.5, 1.0),   # 后50%
        (0.7, 1.0),   # 后30%
        (0.85, 1.0),  # 后15%
        (0.0, 1.0),   # 全部
    ]

    features = []

    for start_ratio, end_ratio in windows:
        start = int(seq_len * start_ratio)
        end = int(seq_len * end_ratio)
        window_data = X[:, start:end, :]

        # 均值
        mean = np.mean(window_data, axis=1)
        # 标准差
        std = np.std(window_data, axis=1)
        # 最大值
        max_val = np.max(window_data, axis=1)
        # 最小值
        min_val = np.min(window_data, axis=1)
        # 中位数
        median = np.median(window_data, axis=1)
        # 峰度
        from scipy.stats import kurtosis
        kurt = kurtosis(window_data, axis=1)
        # 偏度
        from scipy.stats import skew
        skewness = skew(window_data, axis=1)

        # 变化率
        if window_data.shape[1] > 1:
            diff = np.diff(window_data, axis=1)
            mean_diff = np.mean(diff, axis=1)
            std_diff = np.std(diff, axis=1)
        else:
            mean_diff = np.zeros_like(mean)
            std_diff = np.zeros_like(std)

        features.extend([mean, std, max_val, min_val, median, kurt, skewness, mean_diff, std_diff])

    # 拼接所有特征
    X_features = np.concatenate(features, axis=1)
    # ✅ 清理 NaN
    X_features = np.nan_to_num(X_features, nan=0.0)
    return X_features


def extract_enhanced_temporal_features(X_train, y_train, X_val, y_val, X_test):
    """
    增强的时序特征提取器
    使用多尺度CNN + BiLSTM + 注意力
    """
    print("  构建增强时序特征提取器...")

    if len(X_train) == 0:
        feat_dim = 64
        return (np.zeros((len(X_train), feat_dim)),
                np.zeros((len(X_val), feat_dim)),
                np.zeros((len(X_test), feat_dim)),
                None)

    inputs = layers.Input(shape=(X_train.shape[1], X_train.shape[2]))

    # ===== 1. 多尺度卷积 =====
    conv1 = layers.Conv1D(32, kernel_size=3, padding='same', activation='relu')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.MaxPooling1D(pool_size=2)(conv1)

    conv2 = layers.Conv1D(32, kernel_size=7, padding='same', activation='relu')(inputs)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.MaxPooling1D(pool_size=2)(conv2)

    conv3 = layers.Conv1D(32, kernel_size=15, padding='same', activation='relu')(inputs)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.MaxPooling1D(pool_size=2)(conv3)

    # 拼接多尺度特征
    concat = layers.Concatenate(axis=-1)([conv1, conv2, conv3])

    # ===== 2. 通道注意力 =====
    se = layers.GlobalAveragePooling1D()(concat)
    se = layers.Dense(concat.shape[-1] // 4, activation='relu')(se)
    se = layers.Dense(concat.shape[-1], activation='sigmoid')(se)
    se = layers.Reshape((1, concat.shape[-1]))(se)
    attention = layers.Multiply()([concat, se])

    # ===== 3. BiLSTM =====
    bilstm = layers.Bidirectional(layers.LSTM(32, return_sequences=True))(attention)
    bilstm = layers.GlobalAveragePooling1D()(bilstm)

    # ===== 4. 额外：直接用LSTM提取特征 =====
    lstm_out = layers.LSTM(32, return_sequences=False)(inputs)

    # ===== 5. 拼接所有特征 =====
    combined = layers.Concatenate()([bilstm, lstm_out])

    x = layers.Dense(64, activation='relu')(combined)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0005),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 使用类别权重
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

    model.fit(
        X_combined, y_combined,
        epochs=80,
        batch_size=32,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=0
    )

    # 提取特征
    feature_model = Model(inputs=model.input, outputs=model.layers[-2].output)

    X_train_feat = feature_model.predict(X_train, verbose=0)
    X_val_feat = feature_model.predict(X_val, verbose=0)
    X_test_feat = feature_model.predict(X_test, verbose=0)

    # ✅ 清理 NaN
    X_train_feat = np.nan_to_num(X_train_feat, nan=0.0)
    X_val_feat = np.nan_to_num(X_val_feat, nan=0.0)
    X_test_feat = np.nan_to_num(X_test_feat, nan=0.0)

    print(f"  时序特征维度: {X_train_feat.shape[1]}")

    return X_train_feat, X_val_feat, X_test_feat, feature_model


def run_optimized_experiment():
    """
    运行优化实验
    """
    print("="*60)
    print("实验: 多尺度特征融合 + 集成学习 (全面优化版)")
    print("="*60)

    # 加载数据
    all_data, all_labels, _ = load_all_data(BASE_PATH)

    if len(all_data) == 0:
        print("错误: 没有加载到数据!")
        return {}

    # 准备数据
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_train_test_data(
        all_data, all_labels, use_steady=False
    )

    print(f"\n数据维度:")
    print(f"  训练集: {X_train.shape}")
    print(f"  验证集: {X_val.shape}")
    print(f"  测试集: {X_test.shape}")

    # ===== 1. 多尺度稳态特征 =====
    print("\n" + "-"*40)
    print("1. 多尺度稳态特征...")
    print("-"*40)

    X_train_steady = extract_multi_scale_steady_features(X_train)
    X_val_steady = extract_multi_scale_steady_features(X_val)
    X_test_steady = extract_multi_scale_steady_features(X_test)
    print(f"  稳态特征维度: {X_train_steady.shape[1]}")

    # ===== 2. 增强时序特征 =====
    print("\n" + "-"*40)
    print("2. 增强时序特征...")
    print("-"*40)

    X_train_temp, X_val_temp, X_test_temp, _ = extract_enhanced_temporal_features(
        X_train, y_train, X_val, y_val, X_test
    )

    # ===== 3. 特征融合 =====
    print("\n" + "-"*40)
    print("3. 特征融合...")
    print("-"*40)

    X_train_fused = np.concatenate([X_train_steady, X_train_temp], axis=1)
    X_val_fused = np.concatenate([X_val_steady, X_val_temp], axis=1)
    X_test_fused = np.concatenate([X_test_steady, X_test_temp], axis=1)

    # ✅ 清理 NaN
    X_train_fused = np.nan_to_num(X_train_fused, nan=0.0)
    X_val_fused = np.nan_to_num(X_val_fused, nan=0.0)
    X_test_fused = np.nan_to_num(X_test_fused, nan=0.0)

    print(f"  融合特征维度: {X_train_fused.shape[1]}")

    # ===== 4. 标准化 =====
    print("\n" + "-"*40)
    print("4. 特征标准化...")
    print("-"*40)

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_fused)
    X_val_scaled = scaler.transform(X_val_fused)
    X_test_scaled = scaler.transform(X_test_fused)

    # ===== 5. 特征筛选 (使用 RFE) =====
    print("\n" + "-"*40)
    print("5. 特征筛选 (使用 RFE)...")
    print("-"*40)

    # 直接使用 RFE，跳过 SelectKBest
    n_features_to_select = min(45, X_train_scaled.shape[1])
    rfe_estimator = RandomForestClassifier(n_estimators=50, random_state=SEED)
    rfe = RFE(rfe_estimator, n_features_to_select=n_features_to_select, step=5)
    X_train_selected = rfe.fit_transform(X_train_scaled, y_train)
    X_val_selected = rfe.transform(X_val_scaled)
    X_test_selected = rfe.transform(X_test_scaled)
    print(f"  筛选后特征维度: {X_train_selected.shape[1]}")

    # ===== 6. 训练模型 =====
    print("\n" + "-"*40)
    print("6. 训练模型...")
    print("-"*40)

    all_results = {}

    # 6.1 基线: RF + 稳态
    rf_steady = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1
    )
    rf_steady.fit(X_train_steady, y_train)
    acc_steady = rf_steady.score(X_test_steady, y_test)
    all_results['steady'] = acc_steady
    print(f"\n  6.1 RF + 稳态: {acc_steady*100:.2f}%")

    # 6.2 XGBoost
    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbosity=0
        )
        xgb.fit(X_train_selected, y_train)
        acc_xgb = xgb.score(X_test_selected, y_test)
        all_results['xgb'] = acc_xgb
        print(f"  6.2 XGBoost + 融合特征: {acc_xgb*100:.2f}%")

    # 6.3 LightGBM
    if HAS_LGB:
        lgb = LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbosity=-1
        )
        lgb.fit(X_train_selected, y_train)
        acc_lgb = lgb.score(X_test_selected, y_test)
        all_results['lgb'] = acc_lgb
        print(f"  6.3 LightGBM + 融合特征: {acc_lgb*100:.2f}%")

    # 6.4 集成学习 (优化版)
    print(f"  6.4 集成学习 (优化版):")

    # 定义基础模型
    clf1 = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=5,
        random_state=SEED,
        n_jobs=-1
    )
    clf2 = SVC(kernel='rbf', C=2.0, gamma='scale', probability=True, random_state=SEED)
    clf3 = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=SEED
    )
    clf4 = KNeighborsClassifier(n_neighbors=7, weights='distance')

    # 软投票
    ensemble = VotingClassifier(
        estimators=[
            ('rf', clf1),
            ('svm', clf2),
            ('gb', clf3),
            ('knn', clf4)
        ],
        voting='soft',
        weights=[1.2, 1.0, 1.0, 0.8],
        n_jobs=-1
    )
    ensemble.fit(X_train_selected, y_train)
    acc_ensemble = ensemble.score(X_test_selected, y_test)
    all_results['ensemble'] = acc_ensemble
    print(f"    集成学习: {acc_ensemble*100:.2f}%")

    # ===== 7. 结果汇总 =====
    print("\n" + "="*60)
    print("实验结果汇总")
    print("="*60)
    print(f"{'方法':<30} {'准确率':<15}")
    print("-"*50)
    print(f"{'RF + 稳态 (基线)':<30} {acc_steady*100:>10.2f}%")
    if HAS_XGB:
        print(f"{'XGBoost + 融合':<30} {acc_xgb*100:>10.2f}%")
    if HAS_LGB:
        print(f"{'LightGBM + 融合':<30} {acc_lgb*100:>10.2f}%")
    print(f"{'集成学习 (优化版)':<30} {acc_ensemble*100:>10.2f}%")
    print("="*60)

    improvement = (acc_ensemble - acc_steady) * 100
    print(f"\n相对于基线提升: {improvement:+.2f}%")

    # ===== 8. 混淆矩阵 =====
    y_pred_ensemble = ensemble.predict(X_test_selected)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    y_pred_steady = rf_steady.predict(X_test_steady)
    cm_steady = confusion_matrix(y_test, y_pred_steady)
    sns.heatmap(cm_steady, annot=True, fmt='d', cmap='Blues',
                xticklabels=FAULT_NAMES, yticklabels=FAULT_NAMES, ax=axes[0])
    axes[0].set_title(f'Baseline (RF+Steady) Acc: {acc_steady*100:.2f}%', fontsize=12)
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')

    cm_ensemble = confusion_matrix(y_test, y_pred_ensemble)
    sns.heatmap(cm_ensemble, annot=True, fmt='d', cmap='Greens',
                xticklabels=FAULT_NAMES, yticklabels=FAULT_NAMES, ax=axes[1])
    axes[1].set_title(f'Ensemble (Optimized) Acc: {acc_ensemble*100:.2f}%', fontsize=12)
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')

    plt.tight_layout()
    plt.savefig(f'{RESULT_DIR}/optimized_ensemble_results.png', dpi=300, bbox_inches='tight')
    plt.show()

    # ===== 9. 分类报告 =====
    print("\n" + "="*60)
    print("集成学习分类报告")
    print("="*60)
    print(classification_report(y_test, y_pred_ensemble, target_names=FAULT_NAMES))

    # ===== 10. 保存结果 =====
    import pickle
    with open(f'{RESULT_DIR}/optimized_ensemble_results.pkl', 'wb') as f:
        pickle.dump(all_results, f)

    print(f"\n结果已保存到: {RESULT_DIR}/optimized_ensemble_results.pkl")

    return all_results


if __name__ == "__main__":
    results = run_optimized_experiment()