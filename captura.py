#!/usr/bin/env python3
# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
captura.py - Recibe las ventanas del ESP32-S3 (radar HB100) y las guarda con etiqueta.

Instalacion (una vez):   pip install pyserial numpy matplotlib

Ejemplos:
  python captura.py --port COM5 --clase automovil --sesion s01 --lugar uni --distancia 5 --angulo 20 --preview
  python captura.py --port COM5 --clase ninguno   --sesion s01 --lugar uni --notas "viento fuerte"

Como se usa:
  1) Sube radar_captura.ino a la ESP32-S3 y CIERRA el Serial Plotter / Monitor Serie.
  2) Corre este script. Pulsa Enter; espera el mensaje "YA!" y haz la pasada.
  3) Cada pasada guarda N ventanas de 8320 muestras (1.04 s, 8 kHz) en  dataset/<clase>/*.npy
     y una fila por ventana en dataset/metadata.csv (incluye la sesion, para separar
     entrenamiento y validacion por sesiones completas).
  4) Las ventanas con muestras pegadas al techo/piso del amplificador quedan marcadas
     como saturadas en la columna "muestras_saturadas" (y se avisa en pantalla).

Los .npy guardan cuentas crudas del ADC (uint16). Resta la media de cada ventana en tu
preprocesamiento.
"""
import argparse
import csv
import datetime
import os
import struct
import time

import numpy as np
import serial

FS = 8000
N = 8320
MAGIC = b"\xAA\x55\xAA\x55"   # las muestras son de 12 bits, asi que esta secuencia no aparece en los datos
CLASES = ["automovil", "persona", "persona_corriendo", "motocicleta", "ruido"]

# Limites del amplificador (cuentas). Ajustalos si cambias de chip o de Vref.
CLIP_ALTO = 2480   # el techo medido es ~2515
CLIP_BAJO = 90     # el piso medido es ~55


def abrir(port):
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = 921600
    ser.timeout = 3
    ser.dtr = False   # evita que abrir el puerto reinicie la placa
    ser.rts = False
    ser.open()
    time.sleep(0.5)
    ser.reset_input_buffer()
    return ser


def leer_ventana(ser):
    """Devuelve (id, t0_us, muestras) o None si la ventana llego corrupta."""
    buf = b""
    t_ini = time.time()
    while True:                      # sincroniza con la marca de inicio
        b = ser.read(1)
        if not b:
            if time.time() - t_ini > 8:
                raise TimeoutError("No llegan datos del ESP32-S3. Revisa el puerto y que el "
                                   "Serial Plotter este cerrado.")
            continue
        buf = (buf + b)[-4:]
        if buf == MAGIC:
            break
    resto = ser.read(10)
    if len(resto) < 10:
        return None
    n, fid, t0 = struct.unpack("<HII", resto)
    if n != N:
        return None
    datos = ser.read(2 * N)
    chk = ser.read(2)
    if len(datos) < 2 * N or len(chk) < 2:
        return None
    x = np.frombuffer(datos, dtype="<u2").copy()
    if (int(x.sum()) & 0xFFFF) != struct.unpack("<H", chk)[0]:
        return None
    return fid, t0, x


def vista_previa(x):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.ion()
    plt.figure("ultima ventana", figsize=(9, 5))
    plt.clf()
    xf = x.astype(float)
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(xf)
    ax1.set_ylabel("cuentas")
    ax2 = plt.subplot(2, 1, 2)
    ax2.specgram(xf - xf.mean(), NFFT=256, Fs=FS, noverlap=128)
    ax2.set_ylim(0, 1970)
    ax2.set_ylabel("Hz")
    plt.pause(0.1)


def main():
    ap = argparse.ArgumentParser(description="Captura de ventanas del radar HB100")
    ap.add_argument("--port", required=True, help="puerto serie, ej. COM5")
    ap.add_argument("--clase", required=True, choices=CLASES)
    ap.add_argument("--sesion", required=True, help="ej. s01 (una sesion = un lugar/dia/configuracion)")
    ap.add_argument("--lugar", default="uni")
    ap.add_argument("--distancia", type=float, default=0, help="distancia aprox. al sensor (m)")
    ap.add_argument("--angulo", type=float, default=0, help="angulo respecto al eje del sensor (grados)")
    ap.add_argument("--velocidad", type=float, default=0, help="velocidad aprox. (km/h), opcional")
    ap.add_argument("--notas", default="")
    ap.add_argument("--segundos", type=float, default=4, help="duracion de cada pasada")
    ap.add_argument("--espera", type=float, default=3,
                    help="segundos de espera tras el Enter, para alejar la mano antes de empezar")
    ap.add_argument("--salida", default="dataset")
    ap.add_argument("--preview", action="store_true", help="muestra la ultima ventana y su espectrograma")
    a = ap.parse_args()

    carpeta = os.path.join(a.salida, a.clase)
    os.makedirs(carpeta, exist_ok=True)
    csv_path = os.path.join(a.salida, "metadata.csv")
    nuevo = not os.path.exists(csv_path)
    n_ventanas = max(1, int(np.ceil(a.segundos / (N / FS))))

    ser = abrir(a.port)
    try:
        with open(csv_path, "a", newline="", encoding="utf-8") as fcsv:
            w = csv.writer(fcsv)
            if nuevo:
                w.writerow(["archivo", "clase", "sesion", "lugar", "distancia_m", "angulo_deg",
                            "velocidad_kmh", "frame_id", "t0_us", "fs_hz", "n", "min", "max",
                            "media", "desv", "muestras_saturadas", "fecha_hora", "notas"])
            print(f"Clase: {a.clase} | sesion: {a.sesion} | {n_ventanas} ventanas por pasada")
            while True:
                r = input("Enter = grabar una pasada, q = salir: ")
                if r.strip().lower() == "q":
                    break

                if a.espera > 0:
                    print(f"  Aleja la mano del teclado... empiezo en {a.espera:g} s")
                    t_fin = time.time() + a.espera
                    while time.time() < t_fin:
                        time.sleep(0.2)
                        ser.reset_input_buffer()   # evita que se llene el buffer mientras esperas

                # La primera ventana que llega puede contener datos de antes del Enter: se descarta.
                ser.reset_input_buffer()
                while leer_ventana(ser) is None:
                    pass
                print("  YA! haz la pasada ahora...")

                guardadas = 0
                ultimo_id = None
                while guardadas < n_ventanas:
                    v = leer_ventana(ser)
                    if v is None:
                        print("  ventana descartada (checksum o tamano incorrecto)")
                        continue
                    fid, t0, x = v
                    if ultimo_id is not None and fid != ultimo_id + 1:
                        print("  aviso: se perdieron ventanas entre medias")
                    ultimo_id = fid

                    nombre = f"{a.clase}_{a.sesion}_{fid:07d}.npy"
                    np.save(os.path.join(carpeta, nombre), x.astype(np.uint16))
                    sat = int((x >= CLIP_ALTO).sum() + (x <= CLIP_BAJO).sum())
                    w.writerow([os.path.join(a.clase, nombre), a.clase, a.sesion, a.lugar,
                                a.distancia, a.angulo, a.velocidad, fid, t0, FS, N,
                                int(x.min()), int(x.max()), f"{x.mean():.1f}", f"{x.std():.1f}",
                                sat, datetime.datetime.now().isoformat(timespec="seconds"), a.notas])
                    fcsv.flush()
                    guardadas += 1
                    estado = "SATURADA" if sat else "ok"
                    print(f"  ventana {guardadas}/{n_ventanas}: min={x.min()} max={x.max()} "
                          f"desv={x.std():.0f}  {estado}")
                    if a.preview:
                        vista_previa(x)
                print("  pasada guardada.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
