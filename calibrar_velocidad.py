# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
calibrar_velocidad.py - Calibra la estimacion de velocidad con TU dataset.
  1) Mide el perfil del ruido de reposo (el ruido real tiene mucha mas energia en bajas frecuencias que en altas)
     y lo guarda en  radar_clasificador/perfil_ruido.h  para que la placa lo divida al buscar la linea Doppler.
  2) Prueba el estimador sobre todas tus ventanas: cuanto contraste da el ruido y que velocidades salen para
     automovil, persona y persona_corriendo (te sirve para elegir el umbral y comprobar que los numeros son razonables).

Ponlo junto a procesamiento.py (carpeta que contiene dataset/) y corre con F5.
Despues copia radar_clasificador/perfil_ruido.h junto a radar_clasificador.ino y vuelve a subir el sketch.
"""
import os
import numpy as np
import pandas as pd
from procesamiento import espectrograma

RUTA = "dataset"
CREDITO_C = (
    "// Copyright (c) 2026 Carlos Gabriel Martínez Bravo\n"
    "// Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100\n"
    "// Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.\n\n"
)
SALIDA = os.path.join("radar_clasificador", "perfil_ruido.h")
F_BIN_HZ, F0_HZ, C_MS = 31.25, 10.525e9, 299792458.0
BIN_MIN, EXCL = 2, (31, 33)
VALIDOS = [k for k in range(BIN_MIN, 64) if not (EXCL[0] <= k <= EXCL[1])]


def potencia_media(S):                       # igual que en C: potencia = 10^(2 S), promediada en el tiempo
    return np.exp(4.605170186 * S.astype(np.float32)).mean(axis=1)


def velocidad(S, perfil=None):               # copia en Python de pp_velocidad (preproc.h)
    P = potencia_media(S)
    if perfil is not None:
        P = P / perfil
    kp = max(VALIDOS, key=lambda k: P[k])
    med = np.median(P[VALIDOS])
    c = 10 * np.log10(P[kp] / med)
    ks = [k for k in (kp - 1, kp, kp + 1) if k in VALIDOS]
    f = sum(k * P[k] for k in ks) / sum(P[k] for k in ks) * F_BIN_HZ
    return f, f * C_MS / (2 * F0_HZ) * 3.6, c


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(RUTA, "etiquetas_finales.csv"))
    df = df[df.split.isin(["train", "val", "test"])]
    S = {a: espectrograma(np.load(os.path.join(RUTA, a))) for a in df.archivo}

    base = df[(df.etiqueta == "ruido") & (df.split == "train")]
    perfil = np.median([potencia_media(S[a]) for a in base.archivo], axis=0)
    print(f"Perfil de ruido calculado con {len(base)} ventanas de reposo (train).")
    print("Perfil relativo en dB (bin 0..63, de 0 a 1.97 kHz):")
    print(np.round(10 * np.log10(perfil / perfil[40:].mean()), 1))

    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    with open(SALIDA, "w") as f:
        f.write(CREDITO_C + "// Generado por calibrar_velocidad.py\n#pragma once\n#define PP_TIENE_PERFIL\n")
        f.write("static const float PP_PERFIL_RUIDO[64] = {" + ",".join(f"{v:.6g}f" for v in perfil) + "};\n")
    print("Guardado:", SALIDA)

    for nombre, per in [("SIN perfil (como esta ahora en la placa)", None), ("CON perfil", perfil)]:
        print(f"\n=== {nombre} ===")
        r = df[df.etiqueta == "ruido"]
        cr = np.array([velocidad(S[a], per)[2] for a in r.archivo])
        print(f"contraste en reposo (dB): mediana {np.median(cr):.1f} | p95 {np.percentile(cr,95):.1f} | "
              f"p99 {np.percentile(cr,99):.1f} | max {cr.max():.1f}")
        for clase in ["automovil", "persona", "persona_corriendo"]:
            g = df[df.etiqueta == clase]
            if len(g) == 0:
                continue
            res = np.array([velocidad(S[a], per) for a in g.archivo])
            ok = res[:, 2] >= 3.0
            vs = res[ok, 1]
            txt = (f"velocidad km/h: p10 {np.percentile(vs,10):.1f} | mediana {np.median(vs):.1f} | p90 {np.percentile(vs,90):.1f}"
                   if ok.any() else "sin lineas")
            print(f"{clase:<18} {len(g):>4} ventanas | con linea (contraste >= 3 dB): {100*ok.mean():.0f} % | {txt}")
