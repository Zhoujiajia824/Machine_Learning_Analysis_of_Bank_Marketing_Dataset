#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
银行营销数据集机器学习分析
数据集: bank-additional-full.csv
目标: 预测客户是否会订阅定期存款 (y 变量)

本脚本按照以下步骤进行:
1. 数据清洗: 处理未知值, 对无序特征进行one-hot编码, 对有序特征进行标签编码, 标准化数值特征
2. 处理类别不均衡: 使用SMOTE算法合成少数类样本, 并在模型初始化时设置class_weight='balanced'
3. 模型训练: 使用逻辑回归模型, 通过网格搜索和5折交叉验证寻找最优参数C和penalty
4. 模型评估: 计算准确率、召回率、F1分数、假阳性和假阴性, 绘制ROC曲线并计算AUC

作者: Claude Code
日期: 2026-04-14
"""

# 导入必要的库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
# 尝试导入SMOTE用于处理类别不均衡，如果不可用则使用备选方案
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
    print("SMOTE库可用，将使用SMOTE处理类别不均衡")
except ImportError:
    SMOTE = None
    SMOTE_AVAILABLE = False
    print("警告: imbalanced-learn库未安装，将仅使用class_weight='balanced'处理类别不均衡")
    print("要安装imbalanced-learn，请运行: pip install imbalanced-learn")

# 检测scikit-learn版本以兼容不同版本的OneHotEncoder参数
from sklearn import __version__ as sklearn_version
# 解析版本号，检查是否为1.0以上版本
sklearn_major_version = int(sklearn_version.split('.')[0])
sklearn_minor_version = int(sklearn_version.split('.')[1]) if len(sklearn_version.split('.')) > 1 else 0

print(f"检测到scikit-learn版本: {sklearn_version}")

# 快速测试模式 (设置为True以减少运行时间，用于测试)
# 设置为False以使用完整的参数网格进行更全面的搜索
QUICK_TEST = True

import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持 (如果需要显示中文)
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子以确保结果可重现
np.random.seed(42)

print("=" * 80)
print("银行营销数据集机器学习分析")
print("=" * 80)

###############################################################################
# 步骤1: 数据加载和初步探索
###############################################################################
print("\n1. 数据加载和初步探索")
print("-" * 40)

# 加载数据 - 注意数据集使用分号作为分隔符
# sep=';' 指定分隔符为分号
print("正在加载数据集 'bank-additional-full.csv'...")
df = pd.read_csv('bank-additional-full.csv', sep=';')
print(f"数据集加载完成! 形状: {df.shape} (行数: {df.shape[0]}, 列数: {df.shape[1]})")

# 显示前几行数据
print("\n数据的前5行:")
print(df.head())

# 查看数据集的基本信息
print("\n数据集基本信息:")
print(df.info())

# 查看目标变量y的分布
print("\n目标变量 'y' 的分布:")
print(df['y'].value_counts())
print(f"\n订阅比例: {df['y'].value_counts(normalize=True) * 100}")

# 检查缺失值
print("\n检查缺失值:")
print(df.isnull().sum())

# 检查'unknown'值的数量 (数据集使用'unknown'表示缺失信息)
print("\n检查'unknown'值的数量:")
for column in df.columns:
    if df[column].dtype == 'object':
        unknown_count = (df[column] == 'unknown').sum()
        if unknown_count > 0:
            print(f"  {column}: {unknown_count}个'unknown'值 ({unknown_count/len(df)*100:.2f}%)")

###############################################################################
# 步骤2: 数据预处理和特征工程
###############################################################################
print("\n\n2. 数据预处理和特征工程")
print("-" * 40)

# 创建数据副本，避免修改原始数据
df_processed = df.copy()

# 2.1 处理'unknown'值
print("2.1 处理'unknown'值...")
# 对于分类特征中的'unknown'，我们将其视为一个单独的类别
# 这是因为'unknown'可能包含重要信息（例如，客户选择不透露某些信息）
for column in df_processed.columns:
    if df_processed[column].dtype == 'object':
        # 将'unknown'替换为字符串'unknown'以确保一致性
        df_processed[column] = df_processed[column].replace('unknown', 'unknown')

print("   'unknown'值已处理为单独类别")

# 2.2 分离特征和目标变量
print("\n2.2 分离特征和目标变量...")
X = df_processed.drop('y', axis=1)  # 特征
y = df_processed['y']  # 目标变量

# 将目标变量转换为二进制数值 (yes=1, no=0)
# LabelEncoder可以将文本标签转换为数字
label_encoder_y = LabelEncoder()
y_encoded = label_encoder_y.fit_transform(y)
print(f"  目标变量编码: {label_encoder_y.classes_} -> {label_encoder_y.transform(label_encoder_y.classes_)}")

# 2.3 识别特征类型
print("\n2.3 识别特征类型...")

# 数值特征 (连续或离散数值)
numeric_features = ['age', 'duration', 'campaign', 'pdays', 'previous',
                    'emp.var.rate', 'cons.price.idx', 'cons.conf.idx',
                    'euribor3m', 'nr.employed']

# 有序分类特征 (有内在顺序的类别)
# 教育程度: 从低到高有顺序关系
ordinal_features = ['education']

# 无序分类特征 (没有内在顺序的类别)
# 这些特征将使用one-hot编码
categorical_features = ['job', 'marital', 'default', 'housing', 'loan',
                        'contact', 'month', 'day_of_week', 'poutcome']

print(f"  数值特征 ({len(numeric_features)}个): {numeric_features}")
print(f"  有序分类特征 ({len(ordinal_features)}个): {ordinal_features}")
print(f"  无序分类特征 ({len(categorical_features)}个): {categorical_features}")

# 2.4 创建预处理管道
print("\n2.4 创建预处理管道...")

# 对于数值特征: 标准化 (使所有特征具有相同的尺度)
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())  # 标准化: 减去均值，除以标准差
])

# 对于有序分类特征: 使用标签编码 (将类别转换为数字，保留顺序)
ordinal_transformer = Pipeline(steps=[
    ('label_encoder', LabelEncoder())  # 注意: LabelEncoder需要在数组上操作，稍后单独处理
])

# 对于无序分类特征: 使用one-hot编码 (创建二进制列表示每个类别)
# 根据scikit-learn版本选择正确的参数
if sklearn_major_version >= 1 and sklearn_minor_version >= 2:
    # scikit-learn 1.2+ 使用 sparse_output 参数
    onehot_params = {'drop': 'first', 'sparse_output': False, 'handle_unknown': 'ignore'}
    print("  使用OneHotEncoder参数: sparse_output=False (scikit-learn 1.2+)")
elif sklearn_major_version == 1 and sklearn_minor_version >= 0:
    # scikit-learn 1.0.x - 1.1.x 可能使用 sparse 参数
    try:
        # 尝试使用 sparse 参数
        OneHotEncoder(drop='first', sparse=False, handle_unknown='ignore')
        onehot_params = {'drop': 'first', 'sparse': False, 'handle_unknown': 'ignore'}
        print("  使用OneHotEncoder参数: sparse=False (scikit-learn 1.0-1.1)")
    except TypeError:
        # 如果 sparse 参数不被接受，尝试不使用该参数
        onehot_params = {'drop': 'first', 'handle_unknown': 'ignore'}
        print("  使用OneHotEncoder参数: 无sparse参数 (使用默认)")
else:
    # scikit-learn 0.24 及更早版本
    onehot_params = {'drop': 'first', 'sparse': False, 'handle_unknown': 'ignore'}
    print("  使用OneHotEncoder参数: sparse=False (scikit-learn <1.0)")

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(**onehot_params))
    # drop='first': 删除第一个类别以避免多重共线性
    # handle_unknown='ignore': 如果遇到训练时未见的类别，忽略它们
])

# 由于LabelEncoder需要处理一维数组，我们将单独处理有序特征
# 使用ColumnTransformer组合所有转换器
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
        # 有序特征稍后单独处理
    ])

print("  预处理管道创建完成!")

# 2.5 应用预处理
print("\n2.5 应用预处理...")

# 首先处理有序特征
print("  处理有序特征 (education)...")
education_encoder = LabelEncoder()
# 创建education特征的副本并编码
X_education_encoded = education_encoder.fit_transform(X['education'])
education_classes = education_encoder.classes_
print(f"    教育程度编码映射: {dict(zip(education_classes, range(len(education_classes))))}")

# 处理无序特征和数值特征
print("  处理数值特征和无序分类特征...")
X_processed = preprocessor.fit_transform(X)

# 获取one-hot编码后的特征名称
# 这有助于理解生成的特征
onehot_encoder = preprocessor.named_transformers_['cat']['onehot']
categorical_feature_names = []
for i, feature in enumerate(categorical_features):
    categories = onehot_encoder.categories_[i]
    # 删除第一个类别 (因为设置了drop='first')
    for category in categories[1:]:
        categorical_feature_names.append(f"{feature}_{category}")

# 组合所有特征名称
all_feature_names = numeric_features + ['education_encoded'] + categorical_feature_names

# 将处理后的特征转换为DataFrame以便查看
X_processed_df = pd.DataFrame(
    X_processed,
    columns=numeric_features + categorical_feature_names
)

# 添加编码后的教育程度特征
X_processed_df['education_encoded'] = X_education_encoded

print(f"  预处理完成! 特征数量从 {X.shape[1]} 增加到 {X_processed_df.shape[1]}")
print(f"  前5个处理后的特征:")
print(X_processed_df.iloc[:, :5].head())

###############################################################################
# 步骤3: 处理类别不均衡
###############################################################################
print("\n\n3. 处理类别不均衡")
print("-" * 40)

# 查看目标变量的分布
print("目标变量分布:")
y_distribution = pd.Series(y_encoded).value_counts()
print(f"  类别0 (no): {y_distribution[0]} 个样本 ({y_distribution[0]/len(y_encoded)*100:.2f}%)")
print(f"  类别1 (yes): {y_distribution[1]} 个样本 ({y_distribution[1]/len(y_encoded)*100:.2f}%)")

# 3.1 分割数据集
print("\n3.1 分割数据集为训练集和测试集...")
# 使用分层分割以确保训练集和测试集中类别比例相同
X_train, X_test, y_train, y_test = train_test_split(
    X_processed_df, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)
print(f"  训练集大小: {X_train.shape} ({X_train.shape[0]/len(X_processed_df)*100:.1f}%)")
print(f"  测试集大小: {X_test.shape} ({X_test.shape[0]/len(X_processed_df)*100:.1f}%)")

# 3.2 使用SMOTE处理训练集中的类别不均衡
print("\n3.2 处理类别不均衡...")
if SMOTE_AVAILABLE:
    print("  使用SMOTE算法处理类别不均衡...")
    print("  SMOTE (Synthetic Minority Over-sampling Technique) 通过合成新样本来增加少数类的样本数量")
    print("  注意: 只对训练集应用SMOTE，测试集保持原样以评估真实性能")

    # 应用SMOTE
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print(f"  应用SMOTE前训练集分布: 类别0={sum(y_train==0)}, 类别1={sum(y_train==1)}")
    print(f"  应用SMOTE后训练集分布: 类别0={sum(y_train_resampled==0)}, 类别1={sum(y_train_resampled==1)}")
    print("  现在两个类别具有相同数量的样本!")
else:
    print("  SMOTE不可用，将仅使用class_weight='balanced'处理类别不均衡")
    print("  注意: 这会给少数类更高的权重，但不会增加少数类样本数量")
    X_train_resampled, y_train_resampled = X_train, y_train
    print(f"  训练集分布: 类别0={sum(y_train_resampled==0)}, 类别1={sum(y_train_resampled==1)}")

###############################################################################
# 步骤4: 模型训练和参数调优
###############################################################################
print("\n\n4. 模型训练和参数调优")
print("-" * 40)

# 4.1 创建逻辑回归模型
print("4.1 创建逻辑回归模型...")
print("  逻辑回归是一种用于二分类问题的线性模型")
print("  它将特征线性组合并通过sigmoid函数转换为概率")

# 初始化逻辑回归模型
# class_weight='balanced': 自动调整类别权重，给少数类更高权重
# max_iter=1000: 增加最大迭代次数以确保收敛
# random_state=42: 确保结果可重现
logreg = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)

# 4.2 设置参数网格进行网格搜索
print("\n4.2 设置参数网格进行网格搜索...")
# 根据快速测试模式设置参数网格
if QUICK_TEST:
    print("  快速测试模式已启用，使用简化的参数网格")
    param_grid = {
        'C': [0.1, 1, 10],  # 简化参数数量
        'penalty': ['l2']    # 只测试L2正则化
    }
else:
    param_grid = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],  # 正则化强度的倒数，越小表示正则化越强
        'penalty': ['l1', 'l2']  # 正则化类型: l1(Lasso)和l2(Ridge)
    }
print(f"  将搜索以下参数组合:")
print(f"    C (正则化强度): {param_grid['C']}")
print(f"    penalty (正则化类型): {param_grid['penalty']}")

# 4.3 设置交叉验证
print("\n4.3 设置5折交叉验证...")
print("  交叉验证将训练集分为5份，轮流使用其中4份训练，1份验证")
print("  这有助于获得更稳定的性能估计")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 4.4 执行网格搜索
print("\n4.4 执行网格搜索寻找最优参数...")
print("  这可能需要一些时间...")
grid_search = GridSearchCV(
    estimator=logreg,
    param_grid=param_grid,
    cv=cv,
    scoring='f1',  # 使用F1分数作为评估指标 (精确率和召回率的调和平均)
    n_jobs=-1,  # 使用所有可用的CPU核心
    verbose=1
)

# 使用SMOTE处理后的训练数据进行网格搜索
grid_search.fit(X_train_resampled, y_train_resampled)

print("\n网格搜索完成!")
print(f"  最佳参数: {grid_search.best_params_}")
print(f"  最佳交叉验证F1分数: {grid_search.best_score_:.4f}")

# 4.5 使用最佳参数训练最终模型
print("\n4.5 使用最佳参数训练最终模型...")
best_logreg = grid_search.best_estimator_

# 在完整训练集上训练最终模型
best_logreg.fit(X_train_resampled, y_train_resampled)
print("  最终模型训练完成!")

###############################################################################
# 步骤5: 模型评估
###############################################################################
print("\n\n5. 模型评估")
print("-" * 40)

# 5.1 在测试集上进行预测
print("5.1 在测试集上进行预测...")
y_pred = best_logreg.predict(X_test)
y_pred_proba = best_logreg.predict_proba(X_test)[:, 1]  # 预测为类别1的概率

# 5.2 计算评估指标
print("\n5.2 计算评估指标...")

# 准确率: 正确预测的比例
accuracy = accuracy_score(y_test, y_pred)

# 召回率 (敏感度): 真正例率，模型正确识别出的正例占所有实际正例的比例
recall = recall_score(y_test, y_pred)

# F1分数: 精确率和召回率的调和平均，平衡两者的指标
f1 = f1_score(y_test, y_pred)

# 混淆矩阵
conf_matrix = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = conf_matrix.ravel()

print(f"  准确率 (Accuracy): {accuracy:.4f}")
print(f"  召回率 (Recall): {recall:.4f}")
print(f"  F1分数: {f1:.4f}")
print(f"  混淆矩阵:")
print(f"              预测负类    预测正类")
print(f"  实际负类    {tn:8d}    {fp:8d}")
print(f"  实际正类    {fn:8d}    {tp:8d}")
print(f"  假阳性 (FP): {fp} (实际为负但预测为正)")
print(f"  假阴性 (FN): {fn} (实际为正但预测为负)")

# 5.3 分类报告
print("\n5.3 详细分类报告:")
print(classification_report(y_test, y_pred, target_names=['no', 'yes']))

# 5.4 ROC曲线和AUC
print("\n5.4 计算ROC曲线和AUC...")
# ROC曲线显示在不同阈值下真正例率(TPR)和假正例率(FPR)的权衡
# AUC (Area Under Curve) 是ROC曲线下的面积，值越接近1表示模型越好
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

print(f"  AUC (Area Under ROC Curve): {roc_auc:.4f}")
print("  AUC解释:")
print("    0.5: 随机猜测")
print("    0.7-0.8: 一般模型")
print("    0.8-0.9: 良好模型")
print("    >0.9: 优秀模型")

# 5.5 绘制ROC曲线
print("\n5.5 绘制ROC曲线...")
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC曲线 (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机猜测')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('假正例率 (FPR)', fontsize=12)
plt.ylabel('真正例率 (TPR)', fontsize=12)
plt.title('逻辑回归模型的ROC曲线', fontsize=14)
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)

# 保存ROC曲线图像
roc_curve_path = 'roc_curve.png'
plt.savefig(roc_curve_path, dpi=300, bbox_inches='tight')
print(f"  ROC曲线已保存为 '{roc_curve_path}'")

# 5.6 特征重要性分析
print("\n5.6 分析特征重要性...")
# 逻辑回归的系数可以解释为特征重要性
feature_importance = pd.DataFrame({
    'feature': all_feature_names,
    'coefficient': best_logreg.coef_[0]
})
feature_importance['abs_coefficient'] = np.abs(feature_importance['coefficient'])
feature_importance = feature_importance.sort_values('abs_coefficient', ascending=False)

print("  最重要的10个特征:")
print(feature_importance.head(10).to_string(index=False))

# 绘制特征重要性图
plt.figure(figsize=(12, 8))
top_features = feature_importance.head(20)
colors = ['red' if coef < 0 else 'green' for coef in top_features['coefficient']]
plt.barh(range(len(top_features)), top_features['abs_coefficient'], color=colors)
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('特征重要性 (系数绝对值)', fontsize=12)
plt.ylabel('特征', fontsize=12)
plt.title('逻辑回归特征重要性 (前20个特征)', fontsize=14)
plt.gca().invert_yaxis()  # 最重要的特征在顶部
plt.grid(True, alpha=0.3, axis='x')

# 保存特征重要性图像
feature_importance_path = 'feature_importance.png'
plt.savefig(feature_importance_path, dpi=300, bbox_inches='tight')
print(f"  特征重要性图已保存为 '{feature_importance_path}'")

###############################################################################
# 步骤6: 结果总结
###############################################################################
print("\n\n6. 结果总结")
print("-" * 40)
print("数据分析流程已完成! 以下是主要结果:")
print(f"  1. 数据集: {df.shape[0]} 个样本, {df.shape[1]} 个特征")
print(f"  2. 类别不均衡: 原始数据中只有 {y_distribution[1]/len(y_encoded)*100:.1f}% 的正例")
print(f"  3. 最佳模型参数: C={grid_search.best_params_['C']}, penalty={grid_search.best_params_['penalty']}")
print(f"  4. 模型性能:")
print(f"     - 准确率: {accuracy:.4f}")
print(f"     - 召回率: {recall:.4f} (重要指标，因为我们希望尽可能识别出会订阅的客户)")
print(f"     - F1分数: {f1:.4f}")
print(f"     - AUC: {roc_auc:.4f}")
print(f"  5. 假阳性/假阴性:")
print(f"     - 假阳性 (FP): {fp} - 将不会订阅的客户预测为会订阅")
print(f"     - 假阴性 (FN): {fn} - 将会订阅的客户预测为不会订阅")
print(f"  6. 可视化结果已保存:")
print(f"     - ROC曲线: '{roc_curve_path}'")
print(f"     - 特征重要性: '{feature_importance_path}'")

print("\n" + "=" * 80)
print("分析完成! 感谢使用本脚本。")
print("=" * 80)

# 显示所有图形
plt.show()