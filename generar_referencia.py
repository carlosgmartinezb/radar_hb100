# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
generar_referencia.py - Crea prueba_preproc/ventana_ref.h con UNA ventana real y su espectrograma
calculado en Python (la referencia contra la que la ESP32 se compara).

Ponlo junto a procesamiento.py (carpeta que contiene dataset/) y corre con F5.
Opcional: pon en ARCHIVO la ruta de un .npy; si lo dejas en None toma de etiquetas_finales.csv
la ventana de persona_corriendo con mas energia.
"""
import os
import numpy as np
import pandas as pd
from procesamiento import espectrograma, N

CREDITO_C = (
    "// Copyright (c) 2026 Carlos Gabriel Martínez Bravo\n"
    "// Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100\n"
    "// Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.\n\n"
)
RUTA = "dataset"
ARCHIVO = None
SALIDA = os.path.join("prueba_preproc", "ventana_ref.h")

if ARCHIVO is None:
    df = pd.read_csv(os.path.join(RUTA, "etiquetas_finales.csv"))
    df = df[df.etiqueta == "persona_corriendo"].sort_values("desv", ascending=False)
    ARCHIVO = os.path.join(RUTA, df.iloc[0].archivo)
print("Ventana usada:", ARCHIVO)

x = np.load(ARCHIVO).astype(np.uint16)
assert len(x) == N, f"La ventana trae {len(x)} muestras y se esperaban {N}"
S = espectrograma(x)                       # (64 frecuencias, 64 tiempos)

os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
with open(SALIDA, "w") as f:
    f.write(CREDITO_C + f"// Generado por generar_referencia.py a partir de {os.path.basename(ARCHIVO)}\n#pragma once\n#include <stdint.h>\n")
    f.write(f"static const uint16_t VENTANA[{N}] = {{" + ",".join(str(int(v)) for v in x) + "};\n")
    f.write(f"static const float REF[{S.size}] = {{" + ",".join(f"{v:.6f}f" for v in S.ravel()) + "};\n")
print("Guardado:", SALIDA)
print("Primeros 5 valores del espectrograma (frecuencia 0, tiempos 0-4):", np.round(S[0, :5], 4))
