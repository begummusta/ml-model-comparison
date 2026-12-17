# Machine Learning Model Comparison / Makine Öğrenmesi Model Karşılaştırması

Aynı veri üzerinde 5 makine öğrenmesi yönteminin karşılaştırılması: **sınıflandırma** (meme kanseri) ve **regresyon** (konut değeri).

Comparison of 5 machine learning methods on the same data, for both **classification** (breast cancer) and **regression** (housing prices).

## İçerik / Contents

| Görev / Task | Veri seti / Dataset | Yöntemler / Methods |
|---|---|---|
| Sınıflandırma / Classification | Breast Cancer Wisconsin (Diagnostic), 569 kayıt, 30 özellik | Naive Bayes, SVM, KNN, Random Forest, Decision Tree |
| Regresyon / Regression | California Housing, 5.000 örnek, 8 özellik | Linear Regression, SVR, KNN, Random Forest, Decision Tree |

Naive Bayes sürekli değer tahmin edemediği için regresyonda yerine Linear Regression kullanıldı. / Naive Bayes cannot predict continuous values, so Linear Regression is used in the regression task.

## Yöntem / Method

- %80 eğitim, %20 test; `random_state=42`
- Naive Bayes, SVM, KNN, Linear Regression ve SVR için `StandardScaler` (SVR'de hedef de ölçeklenir)
- 5 katlı çapraz doğrulama / 5-fold cross-validation
- Sınıflandırma metrikleri: Accuracy, Precision, Recall, F1 (pozitif sınıf: kötü huylu / malignant)
- Regresyon metrikleri: MAE, RMSE, R²

## Sonuçlar / Results

### Sınıflandırma / Classification

| Model | Accuracy | Precision | Recall | F1 | CV (5-fold) |
|---|---|---|---|---|---|
| Naive Bayes | 0.921 | 0.923 | 0.857 | 0.889 | 0.928 |
| SVM | **0.974** | **1.000** | **0.929** | **0.963** | **0.974** |
| KNN | 0.956 | 0.974 | 0.905 | 0.938 | 0.965 |
| Random Forest | **0.974** | **1.000** | **0.929** | **0.963** | 0.956 |
| Decision Tree | 0.930 | 0.905 | 0.905 | 0.905 | 0.917 |

![Classification comparison](images/classification_model_comparison.png)
![SVM confusion matrix](images/classification_svm_confusion_matrix.png)

SVM ve Random Forest en iyi sonuçları verdi. SVM test setinde 3 kötü huylu vakayı kaçırdı (recall 0.929). / SVM and Random Forest performed best. SVM missed 3 malignant cases in the test set.

### Regresyon / Regression

Hatalar 100 bin $ cinsindendir / Errors are in $100k.

| Model | MAE | RMSE | R² | CV R² (5-fold) |
|---|---|---|---|---|
| Linear Regression | 0.522 | 0.708 | 0.629 | 0.588 |
| SVR | 0.407 | 0.600 | 0.734 | 0.746 |
| KNN | 0.454 | 0.654 | 0.684 | 0.691 |
| Random Forest | **0.396** | **0.588** | **0.744** | **0.753** |
| Decision Tree | 0.537 | 0.869 | 0.441 | 0.501 |

![Regression R2](images/regression_r2_comparison.png)
![Random Forest actual vs predicted](images/regression_rf_actual_vs_predicted.png)

Random Forest en iyi sonucu verdi, SVR çok yakın. Veride hedef değer 5'te (500 bin $) kırpıldığı için gerçek/tahmin grafiğinde 5'te dikey bir sütun görünür. / Random Forest performed best, SVR is very close. The target is capped at 5 ($500k) in the data, which creates the vertical column in the actual vs predicted plot.

## Kurulum / Setup

```bash
git clone <git clone https://github.com/begummusta/ml-model-comparison.git>
cd ml-model-comparison
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma / Usage

```bash
# Sınıflandırma: önce data/data.csv dosyasını ekleyin (bkz. data/README.md)
python classification/classification.py

# Regresyon: veri otomatik indirilir
python regression/regression.py
```

Betikler sonuç tablolarını `results/` altına, grafikleri `images/` altına kaydeder. / The scripts save result tables to `results/` and plots to `images/`.

## Klasör yapısı / Structure

```
ml-model-comparison/
├── classification/classification.py
├── regression/regression.py
├── data/README.md
├── images/
├── results/
├── requirements.txt
└── README.md
```
