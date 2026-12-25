from datasets import load_dataset

dataset = load_dataset("Wuhall/LCQMC")

for split in dataset:
    print("\n", split, "数据集")
    print(dataset[split].to_pandas()["score"].value_counts())