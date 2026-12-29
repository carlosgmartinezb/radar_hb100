# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
ver_ventana.py - Muestra la ultima ventana guardada (senal y espectrograma).

Uso:
  python ver_ventana.py prueba            (carpeta de salida usada en captura.py)
  python ver_ventana.py prueba persona    (opcional: solo una clase)
  python ver_ventana.py                   (usa la carpeta "dataset")
"""
import glob
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

FS = 8000
raiz = sys.argv[1] if len(sys.argv) > 1 else "dataset"
clase = sys.argv[2] if len(sys.argv) > 2 else "*"

archivos = sorted(glob.glob(os.path.join(raiz, clase, "*.npy")), key=os.path.getmtime)
if not archivos:
    sys.exit(f"No hay archivos .npy en {raiz}/{clase}")

f = archivos[-1]
x = np.load(f).astype(float)
print(f, "| min", int(x.min()), "| max", int(x.max()), "| desv", round(x.std(), 1))

fig, (a, b) = plt.subplots(2, 1, figsize=(9, 5))
a.plot(x)
a.set_ylabel("cuentas")
a.set_title(os.path.basename(f))
b.specgram(x - x.mean(), NFFT=256, Fs=FS, noverlap=128)
b.set_ylim(0, 1970)
b.set_ylabel("Hz")
b.set_xlabel("s")
plt.tight_layout()
plt.show()
