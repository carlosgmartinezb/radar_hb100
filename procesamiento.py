# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
procesamiento.py - Preprocesamiento de una ventana del radar.
El MISMO calculo tiene que correr en la ESP32-S3 (ver pasos abajo).

x: 8320 cuentas crudas del ADC (lo que guarda captura.py en los .npy)
-> espectrograma de 64 frecuencias x 64 tiempos, en dB, con media cero.
"""
import numpy as np

FS, N, N_FFT, HOP, N_BINS = 8000, 8320, 256, 128, 64
_VENTANA = np.hanning(N_FFT)
ESCALA_DB = 20.0


def espectrograma(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x - x.mean()                                                       # 1) quitar DC
    tramos = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]     # 2) 64 tramos de 256, salto 128
    mag = np.abs(np.fft.rfft(tramos * _VENTANA, axis=1))[:, :N_BINS]       # 3) Hann + FFT, bins 0..63 (0-1.97 kHz)
    db = 20 * np.log10(mag.T + 1e-6)                                       # 4) a dB -> (frecuencia, tiempo)
    return ((db - db.mean()) / ESCALA_DB).astype(np.float32)               # 5) restar la media de la ventana
