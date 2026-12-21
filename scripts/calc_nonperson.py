import pandas as pd

m = pd.read_csv(r"D:\视觉大作业\results\pacs_mvp_multiseed\per_class_mean.csv")
counts = {0: 389, 1: 457, 2: 346, 3: 135, 4: 324, 5: 288, 6: 405}
m["n"] = m["class"].map(counts)
m["correct"] = m["n"] * m["target_acc_mean"]
print(m[["class", "n", "target_acc_mean", "correct"]].to_string(index=False))
non6 = m[m["class"] != 6]
print("non-person acc:", round(non6["correct"].sum() / non6["n"].sum(), 4))
print("overall acc:", round(m["correct"].sum() / m["n"].sum(), 4))
