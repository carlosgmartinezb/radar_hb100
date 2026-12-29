# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
espectro_reposo.py
Compara el espectro promedio de las ventanas de REPOSO segun la sesion de la que vienen
(ruido, y reposo sacado de persona / automovil / persona_corriendo).
Si una linea fina aparece solo en algunas curvas, es interferencia del lugar u hora, no del objeto.
Ponlo junto a preparar_dataset.py y corre con F5 (necesita dataset/etiquetas_finales.csv).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RUTA = "dataset"
FS, N_FFT = 8000, 1024      # FFT larga para ver lineas finas (7.8 Hz por bin)
MAX_VENTANAS = 60           # por grupo, para que sea rapido

df = pd.read_csv(os.path.join(RUTA, "etiquetas_finales.csv"))
reposo = df[df.etiqueta == "ruido"]

def espectro(x):
    x = np.asarray(x, dtype=float).ravel(); x = x - x.mean()
    n = 1 + (len(x) - N_FFT) // (N_FFT // 2)
    w = np.hanning(N_FFT)
    fr = np.stack([x[i * N_FFT // 2:i * N_FFT // 2 + N_FFT] * w for i in range(n)])
    return (np.abs(np.fft.rfft(fr, axis=1)) ** 2).mean(axis=0)

f = np.fft.rfftfreq(N_FFT, 1 / FS)
plt.figure(figsize=(11, 5))
for origen, g in reposo.groupby("clase_original"):
    g = g.sample(min(MAX_VENTANAS, len(g)), random_state=0)
    P = np.mean([espectro(np.load(os.path.join(RUTA, a))) for a in g.archivo], axis=0)
    plt.plot(f, 10 * np.log10(P + 1e-9), label=f"reposo de {origen} ({len(g)} ventanas)", lw=1)
plt.xlim(0, 2000); plt.xlabel("Frecuencia (Hz)"); plt.ylabel("Potencia (dB)")
plt.title("Espectro de reposo por sesion"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("espectro_reposo.png", dpi=110); plt.show()
print("Guardado: espectro_reposo.png")
