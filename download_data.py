
from datasets import load_dataset

print("正在下载 QEvasion 数据集，请稍等……")

dataset = load_dataset("ailsntua/QEvasion")

print("\n数据集下载成功！")
print(dataset)

for split in dataset:
    print(f"\n数据划分：{split}")
    print(dataset[split][0])
