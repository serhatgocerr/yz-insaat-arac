# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "ridge": {"alpha": 1.0},
    "rastgele_orman": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8, "min_samples_leaf": 2},
    "mlp": {"hidden_layer_sizes": (32, 16), "alpha": 0.01, "learning_rate_init": 0.005, "max_iter": 1000, "early_stopping": False, "random_state": 42},
}

MODUL = "beton"
X, y, gruplar = veri_yukle(MODUL)
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([("sayi", StandardScaler(), sayi)])

adaylar = {
    "Ridge": Pipeline([("on", on_isleme), ("model", Ridge(**PARAMETRELER["ridge"]))]),
    "Rastgele orman": Pipeline([("on", on_isleme), ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42))]),
    "MLP (hedef olcekli)": TransformedTargetRegressor(regressor=Pipeline([("on", on_isleme), ("model", MLPRegressor(**PARAMETRELER["mlp"]))]), transformer=StandardScaler()),
}

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {ad: cv_olc(MODUL, m, X, y, gruplar) for ad, m in adaylar.items()}
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
model = adaylar[secilen].fit(X, y)
model_kaydet(MODUL, model, X, y, cv=sonuclar[secilen], taban=taban, algoritma=secilen,
    parametreler={"on_isleme": "StandardScaler", "cv": "KFold(5, shuffle, random_state=42)", **PARAMETRELER},
    sinirlar=[
        "Eğitim verisi 400 yapay beton karışım numunesinden oluşur; gerçek laboratuvar kür ve sıkıştırma koşullarını yansıtmaz.",
        "Eğitim aralığı dışındaki çok erken/ileri numune yaşları veya alışılmadık su-bağlayıcı oranlarında tahminler güvenilmezdir.",
        "Agrega granülometrisi, çimento sınıfı ve ortam sıcaklığı gibi dayanımı etkileyen etkenler modelde yer almaz.",
    ])
