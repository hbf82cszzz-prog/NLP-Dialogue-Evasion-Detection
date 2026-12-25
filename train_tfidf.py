
from datasets import load_dataset
import pandas as pd
import numpy as np
import os
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

# ==================================
# 1. 加载数据
# ==================================

print("正在加载 QEvasion 数据集...")

dataset = load_dataset("ailsntua/QEvasion")

train_df = dataset["train"].to_pandas()
test_df = pd.read_csv("test_valid.csv")

print("训练集：", len(train_df))
print("测试集：", len(test_df))

# ==================================
# 2. 构造文本输入
# ==================================

def make_text(df):
    question = df["question"].fillna("").astype(str)
    answer = df["interview_answer"].fillna("").astype(str)

    return (
        "Question: " + question +
        " Answer: " + answer
    )

X_train = make_text(train_df)
X_test = make_text(test_df)

y_train = train_df["evasion_label"].astype(str)
y_test = test_df["test_label"].astype(str)

# 固定类别顺序
labels = sorted(y_train.unique())

print("\n类别：", labels)

# ==================================
# 3. 多数类基线
# ==================================

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train.to_frame(), y_train)

dummy_pred = dummy.predict(X_test.to_frame())

print("\n========== 多数类基线 ==========")

print("Accuracy:",
      accuracy_score(y_test, dummy_pred))

print("Macro-F1:",
      f1_score(y_test, dummy_pred,
               labels=labels,
               average="macro",
               zero_division=0))

# ==================================
# 4. TF-IDF + Logistic Regression
# ==================================

print("\n正在训练 TF-IDF + Logistic Regression...")

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2
    )),
    ("clf", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

# ==================================
# 5. 模型预测
# ==================================

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)
macro_f1 = f1_score(
    y_test,
    pred,
    labels=labels,
    average="macro",
    zero_division=0
)

print("\n========== TF-IDF 实验结果 ==========")

print("Accuracy:", round(acc, 4))
print("Macro-F1:", round(macro_f1, 4))

print("\n分类详细报告：")

report = classification_report(
    y_test,
    pred,
    labels=labels,
    zero_division=0,
    output_dict=True
)

print(classification_report(
    y_test,
    pred,
    labels=labels,
    zero_division=0
))

# ==================================
# 6. 混淆矩阵
# ==================================

cm = confusion_matrix(
    y_test,
    pred,
    labels=labels
)

os.makedirs("results", exist_ok=True)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv("results/tfidf_confusion_matrix.csv",
         encoding="utf-8-sig")

# ==================================
# 7. 保存预测结果
# ==================================

result_df = pd.DataFrame({
    "question": test_df["question"],
    "interview_answer": test_df["interview_answer"],
    "true_label": y_test,
    "predicted_label": pred
})

result_df.to_csv(
    "results/tfidf_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================
# 8. 保存实验指标
# ==================================

metrics = {
    "model": "TF-IDF + Logistic Regression",
    "accuracy": float(acc),
    "macro_f1": float(macro_f1),
    "train_size": len(train_df),
    "test_size": len(test_df),
    "parameters": {
        "max_features": 20000,
        "ngram_range": [1, 2],
        "class_weight": "balanced",
        "max_iter": 2000,
        "random_state": 42
    },
    "classification_report": report
}

with open(
    "results/tfidf_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, ensure_ascii=False, indent=4)

print("\n实验完成！结果已保存到 results 文件夹。")