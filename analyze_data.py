
from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt

# 读取数据集
dataset = load_dataset("ailsntua/QEvasion")

for split in ["train", "test"]:

    print("\n" + "=" * 50)
    print("当前数据集：", split)
    print("=" * 50)

    df = dataset[split].to_pandas()

    # 1. 数据基本信息
    print("\n数据形状：", df.shape)

    # 2. 检查缺失值
    print("\n缺失值统计：")
    print(df[[
        "question",
        "interview_answer",
        "clarity_label",
        "evasion_label"
    ]].isnull().sum())

    # 3. 清晰度标签分布
    print("\nClarity Label 分布：")
    print(df["clarity_label"].value_counts(dropna=False))

    # 4. 回避策略标签分布
    print("\nEvasion Label 分布：")
    print(df["evasion_label"].value_counts(dropna=False))

    # 5. 查看人工标注情况
    print("\n人工标注字段分布：")
    for col in ["annotator1", "annotator2", "annotator3"]:
        if col in df.columns:
            print(f"\n{col}:")
            print(df[col].value_counts(dropna=False))

    # 6. 保存数据
    df.to_csv(
        f"{split}_data.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n数据探索完成！")
