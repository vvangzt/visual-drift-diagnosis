# -*- coding: utf-8 -*-
"""Diagnose the PACS cartoon person class failure."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from io import BytesIO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pacs import load_pacs_parquet

OUT = ROOT / "results" / "pacs_mvp"
OUT.mkdir(parents=True, exist_ok=True)


def stack(df):
    return np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])


def main():
    df = load_pacs_parquet()
    feats = pd.read_parquet(ROOT / "data" / "features" / "pacs_vits14_224_photo_cartoon_l2.parquet")
    photo = feats[feats.domain == "photo"].reset_index(drop=True)
    target = feats[feats.domain == "cartoon"].reset_index(drop=True)
    tr, va = train_test_split(photo, test_size=0.2, stratify=photo["label"], random_state=0)
    X_tr, y_tr = stack(tr), tr["label"].to_numpy()
    X_t, y_t = stack(target), target["label"].to_numpy()
    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced")
    clf.fit(scaler.fit_transform(X_tr), y_tr)
    pred = clf.predict(scaler.transform(X_t))

    cm = confusion_matrix(y_t, pred, labels=range(7))
    pd.DataFrame(cm, index=[f"true_{i}" for i in range(7)],
                 columns=[f"pred_{i}" for i in range(7)]).to_csv(OUT / "person_confusion.csv")

    print("target counts:", target["label"].value_counts().sort_index().to_dict())
    print("\nconfusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=[f"true {i}" for i in range(7)],
                       columns=[f"pred {i}" for i in range(7)]))
    row6 = cm[6]
    print("\ntrue class 6 -> predicted:", {i: int(v) for i, v in enumerate(row6)})
    print("predicted 6 <- true:", {i: int(v) for i, v in enumerate(cm[:, 6])})

    # Nearest source prototype for true target class 6
    protos = []
    for c in range(7):
        mu = X_tr[y_tr == c].mean(axis=0)
        mu = mu / (np.linalg.norm(mu) + 1e-12)
        protos.append(mu)
    protos = np.stack(protos)
    X6 = X_t[y_t == 6]
    sims = X6 @ protos.T
    nearest = sims.argmax(axis=1)
    print("\ntrue class 6 nearest source prototype:", {i: int((nearest == i).sum()) for i in range(7)})
    print("mean cosine similarity to source prototypes:",
          {i: round(float(sims[:, i].mean()), 4) for i in range(7)})

    # Sample images: 8 photo class 6, 8 cartoon class 6
    photo6 = df[(df.domain == "photo") & (df.label == 6)].head(8)
    cart6 = df[(df.domain == "cartoon") & (df.label == 6)].head(8)
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.4), dpi=160)
    for j, (_, row) in enumerate(photo6.iterrows()):
        img = Image.open(BytesIO(row["image"]["bytes"])).convert("RGB").resize((160, 160))
        axes[0, j].imshow(img)
        axes[0, j].axis("off")
        axes[0, j].set_title("photo / 6", fontsize=8)
    for j, (_, row) in enumerate(cart6.iterrows()):
        img = Image.open(BytesIO(row["image"]["bytes"])).convert("RGB").resize((160, 160))
        axes[1, j].imshow(img)
        axes[1, j].axis("off")
        axes[1, j].set_title("cartoon / 6", fontsize=8)
    fig.suptitle("PACS class 6 samples: photo vs cartoon", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "person_samples.png", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Person class diagnosis",
        "",
        f"- target class 6 count: {int((y_t == 6).sum())}",
        f"- true class 6 correct: {int(cm[6, 6])} / {int(cm[6].sum())}",
        f"- true class 6 predicted as: {[int(v) for v in cm[6]]}",
        f"- predicted class 6 true labels: {[int(v) for v in cm[:, 6]]}",
        f"- true class 6 nearest source prototype counts: {[int((nearest == i).sum()) for i in range(7)]}",
        f"- mean cosine similarity to source prototypes: {[round(float(sims[:, i].mean()), 4) for i in range(7)]}",
        "",
        "See `person_samples.png` and `person_confusion.csv`.",
    ]
    (OUT / "person_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nsaved:", OUT / "person_samples.png")


if __name__ == "__main__":
    main()
