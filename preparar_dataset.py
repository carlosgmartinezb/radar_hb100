# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
preparar_dataset.py  (v2, leido POR NOMBRE de columna)
Reetiqueta ventanas sin objeto como "ruido" y separa train/val/test POR CAPTURA.
No toca tus .npy ni tu metadata.csv; solo crea dataset/etiquetas_finales.csv

Ponlo en la carpeta que CONTIENE "dataset/" y corre (F5 en Spyder).
"""
import os
import numpy as np
import pandas as pd

# ------------------- EDITA AQUI -------------------
RUTA = "dataset"
GAP_FRAMES = 5            # salto de frame_id >= 5 => otra captura
TRANSITORIAS = ["automovil", "motocicleta", "persona_corriendo"]  # el objeto pasa en 1-3 ventanas
FACTOR_PISO = 2.0         # transitorias: activa si desv > max(FACTOR_PISO*piso, piso+OFFSET_PISO)
OFFSET_PISO = 8.0
DESCARTAR_REPOSO_DE = ["automovil", "motocicleta"]  # su reposo no se manda a ruido (puede traer coches debiles): se marca "descartar"
UMBRAL_PERSONA = None     # persona: None = percentil 95 de la desv. de "ruido"; o pon un numero
EXCLUIR = []              # nombres de .npy a descartar, ej. ["automovil_s00_0000331.npy"]
VERIFICAR_ARCHIVOS = True # ignora filas cuyo .npy ya no existe en la carpeta
FRAC_VAL, FRAC_TEST = 0.15, 0.15
SEMILLA = 0
# --------------------------------------------------

df = pd.read_csv(os.path.join(RUTA, "metadata.csv"))
df["archivo"] = df["archivo"].str.replace("\\", os.sep, regex=False).str.replace("/", os.sep, regex=False)

# 1) Archivos repetidos: el frame_id se reinicia entre capturas y el .npy nuevo SOBREESCRIBE al viejo.
#    Solo la ultima fila de cada nombre corresponde al archivo que existe en disco.
n_rep = df["archivo"].duplicated(keep="last").sum()
df = df.drop_duplicates("archivo", keep="last")
print(f"Filas descartadas por nombre repetido (sobreescritas): {n_rep}")

# 2) Capturas: ventanas consecutivas de la misma clase (agrupar ANTES de quitar archivos)
df = df.sort_values(["clase", "frame_id"]).reset_index(drop=True)
nuevo = (df["clase"] != df["clase"].shift()) | (df["frame_id"].diff() >= GAP_FRAMES)
df["captura"] = nuevo.cumsum()

# 3) Quitar borradas y excluidas
existe = df["archivo"].map(lambda a: os.path.exists(os.path.join(RUTA, a))) if VERIFICAR_ARCHIVOS else True
excluida = df["archivo"].map(os.path.basename).isin(EXCLUIR)
print(f"Sin .npy en carpeta: {(~existe).sum() if VERIFICAR_ARCHIVOS else 'no verificado'} | excluidas a mano: {excluida.sum()}")
df = df[existe & ~excluida].copy()

# 4) Actividad por ventana
umbral_ruido = df.loc[df["clase"] == "ruido", "desv"].quantile(0.95)
umbral_persona = UMBRAL_PERSONA if UMBRAL_PERSONA is not None else umbral_ruido
piso = df.groupby("captura")["desv"].transform(lambda x: x.quantile(0.25))
umbral = np.where(df["clase"].isin(TRANSITORIAS), np.maximum(FACTOR_PISO * piso, piso + OFFSET_PISO),
         np.where(df["clase"] == "persona", umbral_persona, -np.inf))   # ruido: siempre activa (se queda como ruido)
activa = df["desv"] > umbral
print(f"Umbral persona (desv): {umbral_persona:.1f} | piso de ruido tipico: {df.loc[df.clase=='ruido','desv'].median():.1f}")

df["etiqueta"] = np.where(activa, df["clase"], "ruido")
df.loc[~activa & df["clase"].isin(DESCARTAR_REPOSO_DE), "etiqueta"] = "descartar"

# 5) Split por captura, estratificado por clase original
rng = np.random.default_rng(SEMILLA)
df["split"] = "train"
for clase, g in df.groupby("clase"):
    ids = g["captura"].unique(); rng.shuffle(ids); n = len(ids)
    n_val = max(1, round(n * FRAC_VAL)) if n >= 3 else 0
    n_test = max(1, round(n * FRAC_TEST)) if n >= 3 else 0
    df.loc[df["captura"].isin(ids[:n_val]), "split"] = "val"
    df.loc[df["captura"].isin(ids[n_val:n_val + n_test]), "split"] = "test"
    print(f"{clase}: {n} capturas -> train {n-n_val-n_test}, val {n_val}, test {n_test}")

df.loc[df["etiqueta"] == "descartar", "split"] = "descartar"   # no se usan ni para entrenar ni para evaluar
print("\nVentanas por etiqueta y split:"); print(pd.crosstab(df["etiqueta"], df["split"]))
print("\nClase original -> etiqueta final:"); print(pd.crosstab(df["clase"], df["etiqueta"]))

salida = os.path.join(RUTA, "etiquetas_finales.csv")
df[["archivo", "clase", "etiqueta", "captura", "split", "desv"]].rename(
    columns={"clase": "clase_original"}).to_csv(salida, index=False)
print(f"\nGuardado en {salida}")
