# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "lojistik": {"C": 10.0, "class_weight": None, "max_iter": 1000},
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.85},
}

MODUL = "hasar"
X, y, gruplar = veri_yukle(MODUL)
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([("kategori", OneHotEncoder(handle_unknown="ignore"), kategori), ("sayi", StandardScaler(), sayi)])

adaylar = {
    "Lojistik regresyon": Pipeline([("on", on_isleme), ("model", LogisticRegression(**PARAMETRELER["lojistik"], random_state=42))]),
    "Rastgele orman": Pipeline([("on", on_isleme), ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=42))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingClassifier(**PARAMETRELER["gradient_boosting"], random_state=42))]),
}

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {ad: cv_olc(MODUL, m, X, y, gruplar) for ad, m in adaylar.items()}
secilen = max(sonuclar, key=lambda a: sonuclar[a]["accuracy"])
model = adaylar[secilen].fit(X, y)
model_kaydet(MODUL, model, X, y, cv=sonuclar[secilen], taban=taban, algoritma=secilen,
    parametreler={"on_isleme": "OneHotEncoder + StandardScaler", "cv": "StratifiedKFold(5, shuffle, random_state=42)", **PARAMETRELER},
    sinirlar=[
        "Model 400 yapay bina kaydıyla eğitilmiştir; gerçek deprem sonrası hasar tespitinin yerini tutamaz.",
        "Birbirine komşu hasar sınıfları (örneğin Hafif-Orta veya Orta-Ağır) arasındaki sınır durumlarda yanılabilir.",
        "Taşıyıcı sistem düzensizlikleri, donatı detayları ve zemin büyütmesi gibi saha bulguları girdilerde yoktur.",
    ])
