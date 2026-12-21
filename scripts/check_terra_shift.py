import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

df = pd.read_csv(r"D:\视觉大作业\data\terra_incognita\manifest.csv")
src = df[df.location.astype(str) == "100"]
tr, va = train_test_split(src, test_size=0.2, stratify=src.label, random_state=0)
ps = tr.label.value_counts(normalize=True).sort_index()
print("source L100 train distribution:", ps.round(3).to_dict())
for loc in ["38", "43", "46"]:
    t = df[df.location.astype(str) == loc]
    pt = t.label.value_counts(normalize=True).sort_index()
    idx = ps.index.union(pt.index)
    tv = 0.5 * np.abs(ps.reindex(idx, fill_value=0) - pt.reindex(idx, fill_value=0)).sum()
    print(loc, "n", len(t), "TV", round(float(tv), 3))
    print("  target:", pt.round(3).to_dict())
