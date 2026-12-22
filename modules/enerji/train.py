# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "rastgele_orman": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "lineer_log_hedef": True,
}

MODUL = "enerji"
X, y, gruplar = veri_yukle(MODUL)
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([("kategori", OneHotEncoder(handle_unknown="ignore"), kategori), ("sayi", StandardScaler(), sayi)])

adaylar = {
    "Lineer": Pipeline([("on", on_isleme), ("model", LinearRegression())]),
    "Rastgele orman": Pipeline([("on", on_isleme), ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=0))]),
}
if PARAMETRELER["lineer_log_hedef"]:
    adaylar["Lineer + log hedef"] = TransformedTargetRegressor(regressor=Pipeline([("on", on_isleme), ("model", LinearRegression())]), func=np.log, inverse_func=np.exp)

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {ad: cv_olc(MODUL, m, X, y, gruplar) for ad, m in adaylar.items()}
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
model = adaylar[secilen].fit(X, y)
model_kaydet(MODUL, model, X, y, cv=sonuclar[secilen], taban=taban, algoritma=secilen,
    parametreler={"on_isleme": "OneHotEncoder + StandardScaler", "hedef_donusumu": "log" if "log" in secilen else "yok", "cv": "KFold(5, shuffle, random_state=42)", **PARAMETRELER},
    sinirlar=[
        "Eğitim verisi yalnızca 160 yapay bina içerir; gerçek binalarda hata büyük olabilir.",
        "Eğitim aralığının dışındaki değerlerde (örn. çok kalın yalıtım, çok yüksek kat sayısı) tahmin güvenilmezdir.",
        "Yalnızca tabloda yer alan özellikleri görür; kullanıcı davranışı ve bakım durumu gibi etkiler modelde yoktur.",
    ])
