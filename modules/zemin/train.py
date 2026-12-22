# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "lojistik": {"C": 1.0, "class_weight": "balanced", "max_iter": 1000},
    "rastgele_orman": {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"},
    "gradient_boosting": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.85},
}

MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([("sayi", StandardScaler(), sayi)])

adaylar = {
    "Lojistik regresyon": Pipeline([("on", on_isleme), ("model", LogisticRegression(**PARAMETRELER["lojistik"], random_state=42))]),
    "Rastgele orman": Pipeline([("on", on_isleme), ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=42))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingClassifier(**PARAMETRELER["gradient_boosting"], random_state=42))]),
}

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {ad: cv_olc(MODUL, m, X, y, gruplar) for ad, m in adaylar.items()}
secilen = max(sonuclar, key=lambda a: (sonuclar[a]["accuracy"] + sonuclar[a]["recall_pozitif"]) / 2)
model = adaylar[secilen].fit(X, y)
model_kaydet(MODUL, model, X, y, cv=sonuclar[secilen], taban=taban, algoritma=secilen,
    parametreler={"on_isleme": "StandardScaler", "cv": "GroupKFold(5) [sondaj_no]", **PARAMETRELER},
    sinirlar=[
        "Model sınırlı sayıda yapay sondaj verisiyle eğitilmiştir; gerçek geoteknik sıvılaşma analizinin yerine geçmez.",
        "Eğitim aralığı dışındaki PGA, SPT (N1_60) veya yeraltı su seviyesi değerlerinde hatalı sınıflandırma yapabilir.",
        "Deprem büyüklüğü (Mw), tabaka kalınlığı ve plastisite indisi gibi önemli geoteknik parametreler modele dahil değildir.",
    ])
