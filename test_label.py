
from datasets import load_dataset
import pandas as pd
from collections import Counter

# 读取 QEvasion
dataset = load_dataset("ailsntua/QEvasion")

# 读取训练集和测试集
train_df = dataset["train"].to_pandas()
test_df = dataset["test"].to_pandas()

# 检查训练集标签
print("训练集标签数量：")
print(train_df["evasion_label"].value_counts())

# 三位标注者
annotators = ["annotator1", "annotator2", "annotator3"]

# 清理标注内容
for col in annotators:
    test_df[col] = (
        test_df[col]
        .fillna("")
        .astype(str)
        .str.strip()
    )

# 多数投票
def majority_vote(row):
    labels = [
        row[col]
        for col in annotators
        if row[col] != ""
    ]

    counts = Counter(labels)

    if not counts:
        return pd.Series(["", 0, "无有效标注"])

    max_votes = max(counts.values())

    if max_votes >= 2:
        winner = counts.most_common(1)[0][0]

        if max_votes == 3:
            status = "三人一致"
        else:
            status = "两人一致"

        return pd.Series([winner, max_votes, status])

    return pd.Series(["", max_votes, "无多数意见"])


test_df[
    ["test_label", "vote_count", "agreement"]
] = test_df.apply(majority_vote, axis=1)

# 输出投票情况
print("\n测试集标签投票情况：")
print(test_df["agreement"].value_counts())

# 有效测试标签
valid_test = test_df[
    test_df["test_label"] != ""
].copy()

print("\n有效测试样本数量：", len(valid_test))
print("无法达成多数意见的样本：",
      len(test_df) - len(valid_test))

print("\n测试集多数投票标签分布：")
print(valid_test["test_label"].value_counts())

# 保存结果
test_df.to_csv(
    "test_with_consensus.csv",
    index=False,
    encoding="utf-8-sig"
)

valid_test.to_csv(
    "test_valid.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n测试集标签整理完成！")
