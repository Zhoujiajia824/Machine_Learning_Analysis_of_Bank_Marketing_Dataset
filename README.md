# 银行营销数据集机器学习分析

## 📋 项目概述

本项目使用机器学习方法分析银行营销数据集，预测客户是否会订阅定期存款产品。项目实现了完整的机器学习流水线，包括数据预处理、特征工程、类别不均衡处理、模型训练与评估。

**数据集**: Bank Marketing Dataset (bank-additional-full.csv)
**目标变量**: `y` (客户是否会订阅定期存款: yes/no)
**模型**: 逻辑回归 (Logistic Regression)

## 🎯 项目目标

1. 数据清洗和预处理
2. 处理类别不均衡问题
3. 构建和优化逻辑回归模型
4. 评估模型性能并生成可视化结果

## 📁 文件结构

```
bank-marketing-analysis/
├── bank-additional-full.csv      # 原始数据集
├── bank_marketing_analysis.py    # 主分析脚本
├── requirements.txt              # 项目依赖
├── README.md                     # 项目说明文档
├── test_dependencies.py          # 依赖测试脚本
├── .gitignore                    # Git忽略文件
├── roc_curve.png                 # ROC曲线图 (运行后生成)
└── feature_importance.png        # 特征重要性图 (运行后生成)
```

## ⚙️ 环境要求

- Python 3.7 或更高版本
- 依赖库见 `requirements.txt`

## 🔧 安装步骤

### 1. 克隆或下载项目
```bash
git clone <项目地址>
cd bank-marketing-analysis
```

### 2. 创建虚拟环境 (推荐)
```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 3. 安装依赖
```bash
pip install -r requirements.txt
```

### 4. 安装可选依赖 (用于SMOTE算法)
```bash
# 如果需要使用SMOTE算法处理类别不均衡，安装imbalanced-learn
pip install imbalanced-learn
```

### 5. 验证安装
```bash
# 运行依赖测试脚本
python test_dependencies.py
```

如果看到"所有必需依赖已安装"的消息，表示环境配置成功。

## 🚀 快速开始

### 方法1: 直接运行完整分析
```bash
python bank_marketing_analysis.py
```

### 方法2: 分步运行
如果您想了解每个步骤的详细信息，可以逐节运行脚本，或查看脚本中的详细注释。

## 📊 数据集说明

### 数据集来源
- **文件**: `bank-additional-full.csv`
- **大小**: 41,188 行 × 21 列
- **分隔符**: 分号 (`;`)
- **编码**: UTF-8

### 主要特征
1. **客户基本信息**: age, job, marital, education
2. **财务状况**: default, housing, loan
3. **联系信息**: contact, month, day_of_week
4. **营销活动**: duration, campaign, pdays, previous, poutcome
5. **社会经济指标**: emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed
6. **目标变量**: y (订阅定期存款: yes/no)

### 数据特点
- 存在类别不均衡: 仅约11.3%的客户订阅了定期存款
- 包含"unknown"值，需要特殊处理
- 混合了数值型、有序分类和无序分类特征

## 🔍 分析流程

### 1. 数据预处理
- **处理未知值**: 将"unknown"视为单独类别
- **特征编码**:
  - 无序分类特征: One-Hot编码 (如职业、婚姻状况)
  - 有序分类特征: 标签编码 (如教育程度)
  - 数值特征: 标准化处理
- **目标变量编码**: 将"yes"/"no"转换为1/0

### 2. 处理类别不均衡
- **方法1 (推荐)**: 使用SMOTE算法合成少数类样本
- **方法2**: 在模型中使用`class_weight='balanced'`参数
- **注意**: 只对训练集应用SMOTE，测试集保持原样

### 3. 模型训练与优化
- **算法**: 逻辑回归
- **参数调优**: 网格搜索 (C和penalty参数)
- **验证方法**: 5折交叉验证
- **评估指标**: F1分数 (平衡精确率和召回率)

### 4. 模型评估
- **主要指标**: 准确率、召回率、F1分数、AUC
- **混淆矩阵**: 分析假阳性和假阴性
- **可视化**: ROC曲线、特征重要性图

## 📈 预期结果

运行脚本后将输出：

### 1. 控制台输出
```
===============================================================
银行营销数据集机器学习分析
===============================================================

1. 数据加载和初步探索
----------------------------------------
数据集加载完成! 形状: (41188, 21) (行数: 41188, 列数: 21)
目标变量分布: no=36548 (88.73%), yes=4640 (11.27%)

2. 数据预处理和特征工程
----------------------------------------
预处理完成! 特征数量从 20 增加到 47

3. 处理类别不均衡
----------------------------------------
训练集分布: 类别0=25583, 类别1=3248

4. 模型训练和参数调优
----------------------------------------
最佳参数: {'C': 1, 'penalty': 'l2'}
最佳交叉验证F1分数: 0.5848

5. 模型评估
----------------------------------------
准确率 (Accuracy): 0.8631
召回率 (Recall): 0.9001
F1分数: 0.5970
AUC (Area Under ROC Curve): 0.9399

假阳性 (FP): 1553 (实际为负但预测为正)
假阴性 (FN): 139 (实际为正但预测为负)
```

### 2. 生成的可视化文件
- `roc_curve.png`: ROC曲线图，展示模型在不同阈值下的性能
- `feature_importance.png`: 特征重要性图，显示哪些特征对预测最重要

## ⚡ 性能优化

### 快速测试模式
脚本默认启用快速测试模式，使用简化的参数网格加速运行：
- 参数C: [0.1, 1, 10]
- penalty: ['l2']

### 完整模式
要使用完整参数网格进行更全面的搜索，编辑 `bank_marketing_analysis.py` 第41行：
```python
QUICK_TEST = False  # 改为False使用完整参数网格
```

完整模式将搜索：
- C: [0.001, 0.01, 0.1, 1, 10, 100]
- penalty: ['l1', 'l2']

## 🧠 模型结果解释

### 关键指标含义
1. **准确率 (86.31%)**: 模型总体预测正确的比例
2. **召回率 (90.01%)**: 模型正确识别出的正例占所有实际正例的比例
   - 高召回率意味着模型能很好识别出会订阅的客户
   - 这对银行营销很重要，因为漏掉潜在客户（假阴性）的成本很高
3. **F1分数 (59.70%)**: 精确率和召回率的调和平均
4. **AUC (93.99%)**: ROC曲线下面积，值越接近1表示模型越好

### 业务意义
- **假阳性 (1553)**: 将不会订阅的客户预测为会订阅
  - 成本: 不必要的营销资源浪费
- **假阴性 (139)**: 将会订阅的客户预测为不会订阅
  - 成本: 错过潜在业务机会

### 特征重要性
最重要的特征包括：
1. `emp.var.rate` (就业变化率)
2. `month_jun` (6月份联系)
3. `duration` (最后一次联系持续时间)
4. `euribor3m` (3个月欧元银行间拆借利率)

## 🔄 自定义和扩展

### 修改模型参数
在脚本中修改以下部分：
```python
# 修改参数搜索范围
param_grid = {
    'C': [0.001, 0.01, 0.1, 1, 10, 100],
    'penalty': ['l1', 'l2', 'elasticnet'],
    'solver': ['liblinear', 'saga']
}
```

### 尝试其他算法
可以将逻辑回归替换为其他分类算法：
```python
# 例如使用随机森林
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, class_weight='balanced')
```

### 调整数据分割比例
```python
# 修改测试集比例
X_train, X_test, y_train, y_test = train_test_split(
    X_processed_df, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
```

## 🐛 故障排除

### 常见问题

1. **编码错误**
   ```
   UnicodeDecodeError: 'gbk' codec can't decode byte...
   ```
   **解决方案**: 确保文件使用UTF-8编码，或修改脚本中的文件读取代码。

2. **缺少依赖**
   ```
   ModuleNotFoundError: No module named 'sklearn'
   ```
   **解决方案**: 运行 `pip install -r requirements.txt`

3. **SMOTE安装失败**
   ```
   ERROR: Could not find a version that satisfies the requirement imbalanced-learn
   ```
   **解决方案**: 脚本已包含备选方案，可以仅使用`class_weight='balanced'`

4. **运行时间过长**
   **解决方案**: 确保启用了快速测试模式 (QUICK_TEST = True)

### 获取帮助
如果遇到问题，请：
1. 检查Python版本 (需要3.7+)
2. 确保所有依赖已正确安装
3. 查看脚本中的详细错误信息
4. 参考代码中的注释了解每个步骤

## 📚 学习资源

### 相关概念
- **逻辑回归**: 用于二分类问题的线性模型
- **SMOTE**: 合成少数类过采样技术，处理类别不均衡
- **交叉验证**: 评估模型性能的稳健方法
- **ROC曲线**: 展示分类器在不同阈值下的性能

### 进一步学习
1. [Scikit-learn官方文档](https://scikit-learn.org/stable/)
2. [Imbalanced-learn文档](https://imbalanced-learn.org/stable/)
3. [Bank Marketing数据集详情](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)

## 👥 贡献指南

欢迎贡献和改进！请：
1. Fork本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

## 📄 许可证

本项目基于MIT许可证开源 - 查看 [LICENSE](LICENSE) 文件了解详情

## 🙏 致谢

- 数据来源: UCI Machine Learning Repository
- 感谢所有开源库的维护者
- 特别感谢机器学习社区的贡献

---

**最后更新**: 2026年4月14日  
**作者**: Zhoujiajia824  
**版本**: 1.0.0