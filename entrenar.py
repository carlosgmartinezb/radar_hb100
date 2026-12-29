# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
entrenar.py - Entrena una CNN chica con dataset/etiquetas_finales.csv

Ponlo junto a procesamiento.py y preparar_dataset.py y corre con F5.
Instalar una vez:  pip install tensorflow pandas numpy
Genera: modelo.keras, modelo_float.tflite, modelo_int8.tflite, clases.json
"""
import json
import os
import numpy as np
import pandas as pd
from procesamiento import espectrograma

# ------------------- EDITA AQUI -------------------
RUTA = "dataset"
SEMILLA = 0
N_POR_CLASE = 600      # ventanas de entrenamiento por clase (se rellena con copias aumentadas)
RUIDO_MAX = 12.0       # ruido gaussiano agregado: desv. aleatoria entre 0 y este valor (cuentas)
PROB_AUMENTO = 0.8     # probabilidad de aplicar cada aumento
EPOCAS = 60
# --------------------------------------------------


def cargar(df, split):
    sub = df[df.split == split]
    X = np.stack([np.load(os.path.join(RUTA, a)).astype(np.float64) for a in sub.archivo])
    return X, sub.etiqueta.values


def aumentar(x, rng):
    if rng.random() < PROB_AUMENTO:                       # ruido blanco: traslapa pisos de ruido distintos
        x = x + rng.normal(0, rng.uniform(0, RUIDO_MAX), size=x.shape)
    S = espectrograma(x)
    if rng.random() < PROB_AUMENTO:                       # desplazamiento en el tiempo
        S = np.roll(S, int(rng.integers(-12, 13)), axis=1)
    if rng.random() < PROB_AUMENTO:                       # mascara de tiempo
        w = int(rng.integers(1, 9)); i = int(rng.integers(0, S.shape[1] - w)); S[:, i:i + w] = 0
    return S


def construir_train(X, y, clases, rng):
    Xs, ys = [], []
    for c, nombre in enumerate(clases):
        idx = np.where(y == nombre)[0]
        extra = rng.choice(idx, size=max(0, N_POR_CLASE - len(idx)), replace=True)
        for i in np.concatenate([idx, extra]):
            Xs.append(aumentar(X[i], rng)); ys.append(c)
    return np.stack(Xs)[..., None], np.array(ys)


def espectrogramas(X):
    return np.stack([espectrograma(x) for x in X])[..., None]


def crear_modelo(n_clases):
    import tensorflow as tf
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Input((64, 64, 1)),
        L.Conv2D(16, 3, padding="same"), L.BatchNormalization(), L.ReLU(), L.MaxPool2D(2),
        L.Conv2D(32, 3, padding="same"), L.BatchNormalization(), L.ReLU(), L.MaxPool2D(2),
        L.Conv2D(48, 3, padding="same"), L.BatchNormalization(), L.ReLU(), L.MaxPool2D(2),
        L.GlobalAveragePooling2D(), L.Dropout(0.3), L.Dense(n_clases, activation="softmax")])


def evaluar(titulo, modelo, X, y, clases):
    p = modelo.predict(X, verbose=0).argmax(1)
    C = len(clases)
    cm = np.zeros((C, C), int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    print(f"\n=== {titulo}: exactitud {np.trace(cm) / cm.sum():.3f} | F1 macro {f1.mean():.3f}")
    print("Matriz de confusion (filas = real, columnas = predicho):")
    print(pd.DataFrame(cm, index=clases, columns=clases))
    print(pd.DataFrame({"precision": prec, "sensibilidad": rec, "F1": f1}, index=clases).round(3))


def main():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEMILLA)
    rng = np.random.default_rng(SEMILLA)

    df = pd.read_csv(os.path.join(RUTA, "etiquetas_finales.csv"))
    df = df[df.split.isin(["train", "val", "test"]) & (df.etiqueta != "descartar")]
    clases = sorted(df.etiqueta.unique())
    print("Clases:", clases)
    json.dump(clases, open("clases.json", "w"))
    c2i = {c: i for i, c in enumerate(clases)}

    Xtr_raw, ytr_n = cargar(df, "train")
    Xva_raw, yva_n = cargar(df, "val")
    Xte_raw, yte_n = cargar(df, "test")
    Xtr, ytr = construir_train(Xtr_raw, ytr_n, clases, rng)
    Xva, yva = espectrogramas(Xva_raw), np.array([c2i[c] for c in yva_n])
    Xte, yte = espectrogramas(Xte_raw), np.array([c2i[c] for c in yte_n])
    print("train:", Xtr.shape, "| val:", Xva.shape, "| test:", Xte.shape)

    m = crear_modelo(len(clases))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    m.summary()
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCAS, batch_size=32,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])

    evaluar("VALIDACION", m, Xva, yva, clases)
    evaluar("TEST (usalo una sola vez)", m, Xte, yte, clases)

    m.save("modelo.keras")
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    open("modelo_float.tflite", "wb").write(conv.convert())
    try:
        def repr_data():
            for i in rng.choice(len(Xtr), 200, replace=False):
                yield [Xtr[i:i + 1]]
        conv = tf.lite.TFLiteConverter.from_keras_model(m)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = repr_data
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        open("modelo_int8.tflite", "wb").write(conv.convert())
    except Exception as e:
        print("No se pudo exportar int8:", e)
    print("\nGuardado: modelo.keras, modelo_float.tflite, modelo_int8.tflite, clases.json")


if __name__ == "__main__":
    main()
