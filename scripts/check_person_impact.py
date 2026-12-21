import pandas as pd
from scipy.stats import spearmanr

p = r"D:\视觉大作业\results\pacs_mvp\per_class.csv"
df = pd.read_csv(p)
for excl in [[], [6], [3, 6]]:
    d = df[~df["class"].isin(excl)]
    print("exclude", excl, "n", len(d),
          "oracle", round(spearmanr(d.pd_oracle, d.acc_drop).statistic, 3),
          "pseudo", round(spearmanr(d.pd_pseudo, d.acc_drop).statistic, 3))

# target accuracy excluding person (using per_class counts not available; use confusion from diagnostic)
cm = pd.read_csv(r"D:\视觉大作业\results\pacs_mvp\person_confusion.csv", index_col=0).values
total = cm.sum()
correct = cm.trace()
non6_total = total - cm[6].sum()
non6_correct = correct - cm[6, 6]
print("overall acc", correct / total)
print("non-person acc", non6_correct / non6_total)
print("person share", cm[6].sum() / total)
