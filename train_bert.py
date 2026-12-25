import os
import json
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

print("正在加载数据...")

dataset = load_dataset("ailsntua/QEvasion")
train_df = dataset["train"].to_pandas()
test_df = pd.read_csv("test_valid.csv")

labels = sorted(train_df["evasion_label"].unique())
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for label, i in label2id.items()}

train_df["text"] = (
    "Question: " + train_df["question"].astype(str)
    + " Answer: " + train_df["interview_answer"].astype(str)
)
test_df["text"] = (
    "Question: " + test_df["question"].astype(str)
    + " Answer: " + test_df["interview_answer"].astype(str)
)

train_df["label"] = train_df["evasion_label"].map(label2id)
test_df["label"] = test_df["test_label"].map(label2id)

print("训练集：", len(train_df))
print("测试集：", len(test_df))
print("类别数：", len(labels))

print("正在加载 BERT 模型...")
model_name = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

train_encodings = tokenizer(
    train_df["text"].tolist(),
    truncation=True,
    padding=True,
    max_length=256
)

test_encodings = tokenizer(
    test_df["text"].tolist(),
    truncation=True,
    padding=True,
    max_length=256
)


class QEvasionDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(val[idx])
            for key, val in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


train_dataset = QEvasionDataset(
    train_encodings, train_df["label"].tolist()
)
test_dataset = QEvasionDataset(
    test_encodings, test_df["label"].tolist()
)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)


def compute_metrics(eval_pred):
    logits, true_labels = eval_pred
    predictions = logits.argmax(axis=-1)

    return {
        "accuracy": accuracy_score(true_labels, predictions),
        "macro_f1": f1_score(
            true_labels, predictions, average="macro", zero_division=0
        )
    }


training_args = TrainingArguments(
    output_dir="./bert_results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    logging_steps=50,
    save_strategy="no",
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    compute_metrics=compute_metrics
)

print("开始训练 BERT...")
trainer.train()

print("正在预测测试集...")
predictions = trainer.predict(test_dataset)
predicted_ids = predictions.predictions.argmax(axis=-1)

true_labels = test_df["test_label"].tolist()
predicted_labels = [id2label[i] for i in predicted_ids]

print("\n========== BERT 实验结果 ==========")
print("Accuracy:", accuracy_score(true_labels, predicted_labels))
print(
    "Macro-F1:",
    f1_score(true_labels, predicted_labels, average="macro", zero_division=0)
)

print("\n分类报告：")
print(
    classification_report(
        true_labels,
        predicted_labels,
        labels=labels,
        zero_division=0
    )
)

os.makedirs("results", exist_ok=True)

test_df["predicted_label"] = predicted_labels
test_df.to_csv(
    "results/bert_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

metrics = {
    "accuracy": accuracy_score(true_labels, predicted_labels),
    "macro_f1": f1_score(
        true_labels, predicted_labels, average="macro", zero_division=0
    )
}

with open("results/bert_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=4)

print("\nBERT 实验完成！结果已保存到 results 文件夹。")
trainer.save_model("results/bert_model")
tokenizer.save_pretrained("results/bert_model")