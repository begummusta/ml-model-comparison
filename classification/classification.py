"""Breast Cancer Wisconsin: 5 sınıflandırma yönteminin karşılaştırması.

Kullanım: python classification/classification.py [veri_yolu]
Varsayılan veri yolu: data/data.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
veri_yolu = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "data.csv"

# 1) Veriyi yükle
df = pd.read_csv(veri_yolu)
print(df.head())
print(df.info())
print(df["diagnosis"].value_counts())

# 2) Ön işleme: gereksiz sütunları sil, hedefi sayısallaştır (M=1, B=0)
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# 3) Eğitim/test ayırma
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4) Modeller
modeller = {
    "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

# 5) Eğit ve değerlendir
sonuclar = []
for ad, model in modeller.items():
    model.fit(X_train, y_train)
    tahmin = model.predict(X_test)
    sonuclar.append({
        "Model": ad,
        "Accuracy": accuracy_score(y_test, tahmin),
        "Precision": precision_score(y_test, tahmin),
        "Recall": recall_score(y_test, tahmin),
        "F1": f1_score(y_test, tahmin),
        "CV (5-fold)": cross_val_score(model, X, y, cv=5).mean(),
    })

tablo = pd.DataFrame(sonuclar).set_index("Model").round(3)
print(tablo)

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "images").mkdir(exist_ok=True)
tablo.to_csv(ROOT / "results" / "classification_results.csv")

# 6) Grafikler
tablo[["Accuracy", "F1", "CV (5-fold)"]].plot(kind="bar", figsize=(9, 5))
plt.title("Model Karşılaştırması")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.savefig(ROOT / "images" / "classification_model_comparison.png", bbox_inches="tight")
plt.close()

en_iyi = tablo["F1"].idxmax()
cm = confusion_matrix(y_test, modeller[en_iyi].predict(X_test))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(en_iyi)
plt.savefig(ROOT / "images" / "classification_best_confusion_matrix.png", bbox_inches="tight")
plt.close()
print(f"En iyi model (F1): {en_iyi}")
