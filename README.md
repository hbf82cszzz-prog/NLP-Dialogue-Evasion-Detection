NLP Dialogue Evasion Detection
 项目简介
本项目研究基于预训练语言模型的对话回避检测与跨场景迁移，使用 QEvasion 数据集进行对话回避策略分类，并使用 LCQMC 数据集开展跨场景迁移和数据效率实验。

实验内容
1. 多数类基线实验
2. TF-IDF + Logistic Regression 文本分类
3. BERT 对话回避策略分类
4. QEvasion 到 LCQMC 的迁移学习实验
5. 比较 LCQMC 10% 和 30% 训练数据下的模型表现
6. 典型误判案例分析

文件说明
- `train_tfidf.py`：TF-IDF 基线模型训练
- `train_bert.py`：BERT 模型训练
- `train_lcqmc_transfer.py`：LCQMC 迁移实验
- `extract_errors.py`：误判案例提取
- `test_label.py`：测试集标签处理
- `analyze_data.py`：数据分析
- `check_lcqmc.py`：LCQMC 数据检查
- `download_data.py`：数据下载
- 实验结果文件：保存模型预测结果和评价指标

数据集
- QEvasion：英文访谈问答回避策略数据集
- LCQMC：中文句子匹配数据集

实验说明
本项目用于课程研究与实验分析。数据集可通过 Hugging Face Datasets 获取。
