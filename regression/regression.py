"""California Housing: 5 regresyon yönteminin karşılaştırması.

Kullanım: python regression/regression.py
Veri scikit-learn tarafından otomatik indirilir (internet gerekir).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent.parent

# 1) Veriyi yükle (SVR ve çapraz doğrulama hızlı olsun diye 5000 örnek)
df = fetch_california_housing(as_frame=True).frame
df = df.sample(5000, random_state=42)
print(df.head())
print(df.info())
print(df.describe())

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]  # hedef: medyan konut değeri (100 bin $)

# 2) Eğitim/test ayırma
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 3) Modeller
modeller = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "SVR": TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), SVR()),
        transformer=StandardScaler()),
    "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
    "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
}

# 4) Eğit ve değerlendir
sonuclar, tahminler = [], {}
for ad, model in modeller.items():
    model.fit(X_train, y_train)
    tahmin = model.predict(X_test)
    tahminler[ad] = tahmin
    sonuclar.append({
        "Model": ad,
        "MAE": mean_absolute_error(y_test, tahmin),
        "RMSE": np.sqrt(mean_squared_error(y_test, tahmin)),
        "R2": r2_score(y_test, tahmin),
        "CV R2 (5-fold)": cross_val_score(model, X, y, cv=5, scoring="r2").mean(),
    })

tablo = pd.DataFrame(sonuclar).set_index("Model").round(3)
print(tablo)

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "images").mkdir(exist_ok=True)
tablo.to_csv(ROOT / "results" / "regression_results.csv")

# 5) Grafikler
tablo[["R2", "CV R2 (5-fold)"]].plot(kind="bar", figsize=(9, 5))
plt.title("Model Karşılaştırması (R²)")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.savefig(ROOT / "images" / "regression_r2_comparison.png", bbox_inches="tight")
plt.close()

en_iyi = tablo["R2"].idxmax()
plt.figure(figsize=(6, 6))
plt.scatter(y_test, tahminler[en_iyi], alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
plt.xlabel("Gerçek değer")
plt.ylabel("Tahmin")
plt.title(en_iyi)
plt.savefig(ROOT / "images" / "regression_rf_actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print(f"En iyi model (R²): {en_iyi}")
