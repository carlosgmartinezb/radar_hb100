# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
baseline.py - Modelos simples para comparar contra la CNN (mismas ventanas, mismo train/val/test).

  A) solo energia:   umbral/arbol sobre la desviacion estandar de la ventana (1 numero por ventana)
  B) caracteristicas espectrales + arbol de decision y regresion logistica (17 numeros por ventana)

Ponlo junto a procesamiento.py (carpeta que contiene dataset/) y corre con F5.
Necesita:  pip install scikit-learn joblib
Genera: baseline_arbol.joblib, baseline_logistica.joblib, baseline_resultados.csv
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from procesamiento import espectrograma

RUTA = "dataset"
CLASES = ["automovil", "persona", "persona_corriendo", "ruido"]


def caracteristicas(x):
    """17 numeros: desviacion estandar cruda + media y variacion en el tiempo de 8 bandas del espectrograma (dB normalizado)."""
    x = np.asarray(x, dtype=float)
    S = espectrograma(x)                                   # (64 frecuencias, 64 tiempos)
    bandas = S.reshape(8, 8, 64).mean(axis=1)              # (8 bandas, 64 tiempos)
    return np.concatenate([[np.log(x.std() + 1e-6)], bandas.mean(axis=1), bandas.std(axis=1)])


def cargar(df):
    X = np.stack([caracteristicas(np.load(os.path.join(RUTA, a))) for a in df.archivo])
    return X, df.etiqueta.values


def informe(nombre, modelo, X, filas):
    for split, (Xs, ys) in X.items():
        p = modelo.predict(Xs)
        cm = confusion_matrix(ys, p, labels=CLASES)
        acc, f1 = accuracy_score(ys, p), f1_score(ys, p, average="macro")
        filas.append({"modelo": nombre, "split": split, "exactitud": round(acc, 3), "F1_macro": round(f1, 3)})
        if split == "test":
            print(f"\n=== {nombre} | TEST: exactitud {acc:.3f} | F1 macro {f1:.3f}")
            print(pd.DataFrame(cm, index=CLASES, columns=CLASES))


df = pd.read_csv(os.path.join(RUTA, "etiquetas_finales.csv"))
df = df[df.split.isin(["train", "val", "test"])]
partes = {s: df[df.split == s] for s in ["train", "val", "test"]}
datos = {s: cargar(d) for s, d in partes.items()}
Xtr, ytr = datos["train"]
evalua = {s: datos[s] for s in ["val", "test"]}
filas = []

# A) solo energia (columna 0 = log de la desviacion estandar)
arbol_e = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(Xtr[:, :1], ytr)
informe("A) arbol solo con la desviacion estandar", arbol_e, {s: (X[:, :1], y) for s, (X, y) in evalua.items()}, filas)

# B) caracteristicas espectrales
arbol = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=0).fit(Xtr, ytr)
logis = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xtr, ytr)
informe("B1) arbol de decision (17 caracteristicas)", arbol, evalua, filas)
informe("B2) regresion logistica (17 caracteristicas)", logis, evalua, filas)

joblib.dump(arbol, "baseline_arbol.joblib")
joblib.dump(logis, "baseline_logistica.joblib")
pd.DataFrame(filas).to_csv("baseline_resultados.csv", index=False)
print("\nGuardado: baseline_arbol.joblib, baseline_logistica.joblib, baseline_resultados.csv")
print("Referencia CNN (test): exactitud 0.974 | F1 macro 0.971")
