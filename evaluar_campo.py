# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
evaluar_campo.py - Compara lo que CONTO la placa con lo que MARCASTE tu durante la prueba de campo.

Uso:  python evaluar_campo.py campo/ventanas_<sesion>_<fecha>.csv     (registrar_campo.py lo llama solo al terminar)
Genera junto a ese archivo:  eventos_*.csv, matriz_*.csv, resumen_*.csv        (regla por CORRIDAS, la recomendada)
                             eventos_placa_*.csv, matriz_placa_*.csv, resumen_placa_*.csv   (contadores tal como los conto la placa)

Dos formas de contar eventos a partir de las ventanas:
  - "placa":    la regla del firmware (clase distinta de ruido con probabilidad >= 0.70 y distinta de la ventana anterior).
  - "corridas": un evento es un grupo de ventanas seguidas con objeto (probabilidad >= P_ENTRADA, se tolera HUECO_MAX
                ventana de ruido en medio); su clase se decide por votacion (suma de probabilidades en el grupo).
                Evita contar dos veces un mismo paso cuando la clase se alterna y no pierde pasos con confianza 0.5-0.7.

Un EVENTO de la placa es cada vez que sube su contador n_<clase>. Un EVENTO REAL es cada tecla que marcaste.
Se emparejan si el evento de la placa llega entre ANTES_S segundos antes y DESPUES_S despues de tu marca
(la placa responde al final de la ventana de 1.04 s + ~0.5 s de calculo, asi que casi siempre llega despues).
"""
import os
import sys
import numpy as np
import pandas as pd

ANTES_S = 1.5      # la placa pudo responder hasta 1.5 s ANTES de que pulsaras la tecla (si la pulsaste tarde)
DESPUES_S = 4.0    # ...o hasta 4 s DESPUES
CLASES_PLACA = ["automovil", "persona", "persona_corriendo"]
P_ENTRADA = 0.50   # corridas: una ventana cuenta como "con objeto" si su clase no es ruido y su probabilidad >= esto
HUECO_MAX = 1      # corridas: ventanas de ruido toleradas dentro de una misma pasada


def eventos_placa(v):
    ev = []
    for col in [c for c in v.columns if c.startswith("n_")]:
        d = v[col].astype(float).diff().fillna(0)
        for i in v.index[d > 0]:
            ev += [(v.loc[i, "fecha_hora"], col[2:])] * int(d[i])
    return sorted(ev)


def eventos_corridas(v, p_entrada=None, hueco=None):
    p_entrada = P_ENTRADA if p_entrada is None else p_entrada
    hueco = HUECO_MAX if hueco is None else hueco
    corridas, cur, vacias = [], [], 0
    for i, (clase, prob) in enumerate(zip(v["clase"], v["prob"].astype(float))):
        if clase != "ruido" and prob >= p_entrada:
            cur.append(i); vacias = 0
        elif cur:
            vacias += 1
            if vacias > hueco:
                corridas.append(cur); cur, vacias = [], 0
    if cur:
        corridas.append(cur)
    ev = []
    for idx in corridas:
        sub = v.iloc[idx]
        suma = {c: sub["p_" + c].astype(float).sum() for c in CLASES_PLACA if "p_" + c in sub.columns}
        clase = max(suma, key=suma.get)
        t = sub.loc[sub["p_" + clase].astype(float).idxmax(), "fecha_hora"]
        ev.append((t, clase))
    return sorted(ev)


def eventos_reales(m):
    marcas = []
    for _, r in m.iterrows():
        if r["clase_real"] == "DESHACER":
            if marcas:
                marcas.pop()
        else:
            marcas.append((r["fecha_hora"], r["clase_real"]))
    return sorted(marcas)


def emparejar(pred, real):
    usado = [False] * len(real)
    res = []                                   # (t_placa, clase_placa, t_real, clase_real)
    pendientes = []

    def candidato(t, clase=None):
        mejor, md = None, None
        for j, (tr, cr) in enumerate(real):
            if usado[j] or (clase is not None and cr != clase):
                continue
            dt = (t - tr).total_seconds()
            if -ANTES_S <= dt <= DESPUES_S and (md is None or abs(dt) < md):
                mejor, md = j, abs(dt)
        return mejor

    for t, c in pred:                          # 1) mismo tipo
        j = candidato(t, c)
        if j is None:
            pendientes.append((t, c))
        else:
            usado[j] = True
            res.append((t, c, real[j][0], real[j][1]))
    for t, c in pendientes:                    # 2) distinto tipo cercano = confusion; si no, falso positivo
        j = candidato(t)
        if j is None:
            res.append((t, c, pd.NaT, "ninguno"))
        else:
            usado[j] = True
            res.append((t, c, real[j][0], real[j][1]))
    for j, (tr, cr) in enumerate(real):        # 3) marcas sin evento de la placa = no detectado
        if not usado[j]:
            res.append((pd.NaT, "ninguno", tr, cr))
    return res


def _tabla(pred, real):
    ev = pd.DataFrame(emparejar(pred, real), columns=["t_placa", "clase_placa", "t_real", "clase_real"])
    filas = CLASES_PLACA + ["otro", "ninguno"]
    cols = CLASES_PLACA + ["ninguno"]
    cm = pd.DataFrame(0, index=filas, columns=cols)
    for _, r in ev.iterrows():
        if r.clase_real in cm.index and r.clase_placa in cm.columns:
            cm.loc[r.clase_real, r.clase_placa] += 1
    filas_res = []
    for c in CLASES_PLACA:
        tp = cm.loc[c, c]
        fp = cm[c].sum() - tp
        fn = cm.loc[c].sum() - tp
        filas_res.append({"clase": c, "reales": int(cm.loc[c].sum()), "detectados_ok": int(tp), "falsos_positivos": int(fp),
                          "no_detectados_o_confundidos": int(fn),
                          "precision": round(tp / (tp + fp), 3) if tp + fp else np.nan,
                          "sensibilidad": round(tp / (tp + fn), 3) if tp + fn else np.nan})
    cm.index.name = "real \\ placa"
    return ev, cm, pd.DataFrame(filas_res)


def evaluar(ruta_ventanas, ruta_marcas=None):
    """Devuelve {"corridas": (ev, cm, resumen), "placa": (ev, cm, resumen)} y guarda los CSV."""
    ruta_marcas = ruta_marcas or ruta_ventanas.replace("ventanas_", "marcas_")
    try:
        v = pd.read_csv(ruta_ventanas, on_bad_lines="skip")
    except pd.errors.EmptyDataError:
        raise ValueError("el archivo de ventanas esta vacio (no llego ninguna linea de la placa)")
    v["fecha_hora"] = pd.to_datetime(v["fecha_hora"])
    m = pd.read_csv(ruta_marcas) if os.path.exists(ruta_marcas) else pd.DataFrame(columns=["fecha_hora", "clase_real"])
    m["fecha_hora"] = pd.to_datetime(m["fecha_hora"])
    real = eventos_reales(m)
    out = {}
    for nombre, pred, pref in [("corridas", eventos_corridas(v), ""), ("placa", eventos_placa(v), "placa_")]:
        ev, cm, resumen = _tabla(pred, real)
        base = ruta_ventanas.replace("ventanas_", "{}_" + pref)
        ev.to_csv(base.format("eventos"), index=False)
        cm.to_csv(base.format("matriz"))
        resumen.to_csv(base.format("resumen"), index=False)
        out[nombre] = (ev, cm, resumen)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Uso: python evaluar_campo.py campo/ventanas_<sesion>_<fecha>.csv")
    for nombre, (ev, cm, resumen) in evaluar(sys.argv[1]).items():
        print(f"\n##### Regla: {nombre} #####")
        print("Matriz de confusion de EVENTOS (filas = lo que paso, columnas = lo que conto la placa):")
        print(cm)
        print("\nResumen por clase:")
        print(resumen.to_string(index=False))
