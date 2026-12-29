# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
ver_espectrogramas.py
Dibuja espectrogramas de ventanas al azar para revisar a ojo el reetiquetado.
Ponlo junto a preparar_dataset.py (en la carpeta que contiene "dataset/") y corre con F5.
Necesita dataset/etiquetas_finales.csv (lo crea preparar_dataset.py).
  Figura 1: N ventanas al azar por ETIQUETA FINAL (lo que veria el modelo).
  Figura 2: ventanas que pasaron de su clase original a RUIDO (para verificar que no mandaste objetos reales a ruido).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------- EDITA AQUI -------------------
RUTA = "dataset"
N = 6                     # ventanas por fila
SEMILLA = 1               # cambia el numero para ver otras ventanas
FS, N_FFT, HOP, N_BINS = 8000, 256, 128, 64   # igual que tu preprocesamiento (0 a ~1.97 kHz)
# --------------------------------------------------

def espectrograma_db(x):
    x = np.asarray(x, dtype=float).ravel()
    x = x - x.mean()                                   # quita la componente DC (~1345 cuentas)
    w = np.hanning(N_FFT)
    n_fr = 1 + (len(x) - N_FFT) // HOP
    fr = np.stack([x[i * HOP:i * HOP + N_FFT] * w for i in range(n_fr)])
    mag = np.abs(np.fft.rfft(fr, axis=1))[:, :N_BINS]  # (tiempo, 64 bins)
    return 20 * np.log10(mag.T + 1e-6)                 # (frecuencia, tiempo)

def dibujar(filas, titulo, nombre_png):
    fig, ax = plt.subplots(len(filas), N, figsize=(2.6 * N, 2.3 * len(filas)), squeeze=False)
    for r, (nombre, sub) in enumerate(filas):
        for c in range(N):
            a = ax[r][c]; a.axis("off")
            if c >= len(sub):
                continue
            f = sub.iloc[c]
            S = espectrograma_db(np.load(os.path.join(RUTA, f["archivo"])))
            a.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-20, vmax=80,
                     extent=[0, 1.04, 0, N_BINS * FS / N_FFT / 1000])
            a.set_title(f"{nombre}  σ={f['desv']:.0f}", fontsize=8)
    fig.suptitle(titulo + "   (eje x: 0-1.04 s, eje y: 0-1.97 kHz)")
    plt.tight_layout()
    plt.savefig(nombre_png, dpi=110)
    plt.show()

df = pd.read_csv(os.path.join(RUTA, "etiquetas_finales.csv"))

# Figura 1: por etiqueta final
filas = [(e, df[df.etiqueta == e].sample(min(N, (df.etiqueta == e).sum()), random_state=SEMILLA))
         for e in ["ruido", "persona", "persona_corriendo", "automovil", "motocicleta"] if (df.etiqueta == e).any()]
dibujar(filas, "Ventanas por etiqueta final", "revision_etiquetas.png")

# Figura 2: las que pasaron a ruido desde otra clase
mov = df[(df.clase_original != "ruido") & (df.etiqueta == "ruido")]
filas = [(f"{c}->ruido", mov[mov.clase_original == c].sample(min(N, (mov.clase_original == c).sum()), random_state=SEMILLA))
         for c in mov.clase_original.unique()]
dibujar(filas, "Ventanas reetiquetadas como ruido", "revision_a_ruido.png")
print("Guardado: revision_etiquetas.png y revision_a_ruido.png")
