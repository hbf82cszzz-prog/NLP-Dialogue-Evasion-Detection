import pandas as pd

df = pd.read_csv("results/bert_predictions.csv")

label_map = {
    0: "Claims ignorance",
    1: "Clarification",
    2: "Declining to answer",
    3: "Deflection",
    4: "Dodging",
    5: "Explicit",
    6: "General",
    7: "Implicit",
    8: "Partial/half-answer"
}

df["true_label"] = df["label"].map(label_map)

errors = df[df["true_label"] != df["predicted_label"]]

print("误判总数：", len(errors))
print("\n五个误判案例：")

for i, (_, row) in enumerate(errors.head(5).iterrows(), 1):
    print(f"\n案例{i}")
    print("真实类别：", row["true_label"])
    print("预测类别：", row["predicted_label"])
    print("文本：", row["text"])