# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "ridge": {"alpha": 1.0},
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8, "min_samples_leaf": 3},
    "log_hedef": True,
}

MODUL = "sure"
X, y, gruplar = veri_yukle(MODUL)
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([("kategori", OneHotEncoder(handle_unknown="ignore"), kategori), ("sayi", StandardScaler(), sayi)])

adaylar = {
    "Ridge": Pipeline([("on", on_isleme), ("model", Ridge(**PARAMETRELER["ridge"]))]),
    "Rastgele orman": Pipeline([("on", on_isleme), ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42))]),
}
if PARAMETRELER["log_hedef"]:
    adaylar["Ridge + log hedef"] = TransformedTargetRegressor(regressor=Pipeline([("on", on_isleme), ("model", Ridge(**PARAMETRELER["ridge"]))]), func=np.log, inverse_func=np.exp)
    adaylar["Gradient Boosting + log hedef"] = TransformedTargetRegressor(regressor=Pipeline([("on", on_isleme), ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42))]), func=np.log, inverse_func=np.exp)

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {ad: cv_olc(MODUL, m, X, y, gruplar) for ad, m in adaylar.items()}
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
model = adaylar[secilen].fit(X, y)
model_kaydet(MODUL, model, X, y, cv=sonuclar[secilen], taban=taban, algoritma=secilen,
    parametreler={"on_isleme": "OneHotEncoder + StandardScaler", "hedef_donusumu": "log" if "log" in secilen else "yok", "cv": "KFold(5, shuffle, random_state=42)", **PARAMETRELER},
    sinirlar=[
        "Model yalnızca 400 yapay projeden öğrenmiştir; şantiye organizasyonu, ekip sayısı ve hava koşulları dikkate alınmaz.",
        "Eğitim aralığı dışındaki proje alanları ve kat sayılarında süre tahmini gerçekçi olmayabilir.",
        "Ruhsat süreçleri, tedarik gecikmeleri ve finansman aksaklıkları gibi saha dışı etkenler modelde yer almaz.",
    ])
