
import os
import json
import numpy as np
import pandas as pd
import torch

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import accuracy_score, f1_score, classification_report


# 1. 加载 LCQMC 数据
print("正在加载 LCQMC...")
dataset = load_dataset("Wuhall/LCQMC")

train_df = dataset["train"].to_pandas()
test_df = dataset["test"].to_pandas()

print("训练集：", len(train_df))
print("测试集：", len(test_df))


# 2. 整理文本和标签
def prepare_text(df):
    texts = (
        "Question 1: " + df["sentence1"].astype(str)
        + " Question 2: " + df["sentence2"].astype(str)
    )
    labels = df["score"].astype(int).tolist()
    return texts.tolist(), labels


train_texts, train_labels = prepare_text(train_df)
test_texts, test_labels = prepare_text(test_df)


# 3. 加载原 QEvasion BERT 的 tokenizer
model_path = "results/bert_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)

train_encodings = tokenizer(
    train_texts,
    truncation=True,
    padding="max_length",
    max_length=128
)

test_encodings = tokenizer(
    test_texts,
    truncation=True,
    padding="max_length",
    max_length=128
)


# 4. 创建数据集
class LCQMCDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(value[idx])
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


test_dataset = LCQMCDataset(test_encodings, test_labels)


# 5. 评价指标
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(
            labels, predictions, average="macro", zero_division=0
        )
    }


# 6. 分别使用10%、30%、100%的训练数据
os.makedirs("results/lcqmc_transfer", exist_ok=True)

results = []

for ratio in [0.1, 0.3, 1.0]:

    print("\n==============================")
    print("开始训练，数据比例：", ratio)
    print("==============================")

    # 固定随机种子，保证抽样可重复
    sampled_df = train_df.sample(
        frac=ratio,
        random_state=42
    ).reset_index(drop=True)

    sampled_texts, sampled_labels = prepare_text(sampled_df)

    sampled_encodings = tokenizer(
        sampled_texts,
        truncation=True,
        padding="max_length",
        max_length=128
    )

    train_dataset = LCQMCDataset(
        sampled_encodings,
        sampled_labels
    )

    # 从 QEvasion 已训练模型加载编码器，
    # 将原来的九分类输出层改为二分类
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=2,
        ignore_mismatched_sizes=True,
        id2label={0: "different", 1: "similar"},
        label2id={"different": 0, "similar": 1}
    )

    training_args = TrainingArguments(
        output_dir=f"./lcqmc_results_{int(ratio * 100)}",
        num_train_epochs=1,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        save_strategy="no",
        report_to="none",
        seed=42
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        compute_metrics=compute_metrics
    )

    print("训练样本数：", len(train_dataset))
    trainer.train()

    print("正在测试...")
    prediction_output = trainer.predict(test_dataset)

    predictions = np.argmax(
        prediction_output.predictions,
        axis=-1
    )

    accuracy = accuracy_score(test_labels, predictions)
    macro_f1 = f1_score(
        test_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    print("数据比例：", ratio)
    print("Accuracy：", accuracy)
    print("Macro-F1：", macro_f1)

    results.append({
        "data_ratio": ratio,
        "train_samples": len(train_dataset),
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

    # 保存每组预测结果
    pd.DataFrame({
        "sentence1": test_df["sentence1"],
        "sentence2": test_df["sentence2"],
        "true_label": test_labels,
        "predicted_label": predictions
    }).to_csv(
        f"results/lcqmc_transfer/predictions_{int(ratio * 100)}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 保存分类报告
    report = classification_report(
        test_labels,
        predictions,
        labels=[0, 1],
        target_names=["different", "similar"],
        zero_division=0,
        output_dict=True
    )

    with open(
        f"results/lcqmc_transfer/report_{int(ratio * 100)}.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    del trainer, model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# 7. 保存全部实验结果
result_df = pd.DataFrame(results)

result_df.to_csv(
    "results/lcqmc_transfer/metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n全部迁移实验完成！")
print(result_df)
