# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
lanzar.py - Lanzador para Spyder (o cualquier editor de Python).

Coloca en la MISMA carpeta:  lanzar.py, captura.py, ver_ventana.py

Uso:
  1) Edita las variables de abajo.
  2) Pulsa Run (F5).
  3) Para capturar: ACCION = "capturar". Haz clic en la consola, pulsa Enter, espera "YA!" y haz la pasada.
  4) Para ver la ultima ventana guardada: ACCION = "ver" y pulsa F5 otra vez.

Antes de capturar:
  - Sube radar_captura.ino a la ESP32-S3 y cierra el Serial Plotter / Monitor Serie de Arduino.
  - Instala las librerias una vez, escribiendo en la consola de Spyder:
        %pip install pyserial numpy matplotlib
"""
import os
import runpy
import sys

# ------------------- EDITA AQUI -------------------
ACCION = "ver"      # "capturar" o "ver"
PUERTO = "COM5"
CLASE = "persona_corriendo"        # automovil, persona, motocicleta, ruido
SESION = "s00"           # una sesion = un lugar/dia/configuracion (s01, s02, ...)
LUGAR = "explanada"
DISTANCIA = 0            # distancia aprox. al sensor (m)
ANGULO = 0               # angulo respecto al eje del sensor (grados)
VELOCIDAD = 0            # velocidad aprox. (km/h), opcional
NOTAS = ""
SEGUNDOS = 10            # duracion de cada pasada
ESPERA = 3               # segundos tras el Enter para alejar la mano / ponerte en tu lugar para sacar pruebas
SALIDA = "prueba"        # "prueba" para ensayos; "dataset" para datos reales
VER_MODO = "activa"      # solo para ACCION = "ver": "ultima", "activa" (la de mas movimiento de las
                         # ultimas 30) o un numero (1 = la ultima, 2 = la anterior, ...)
# --------------------------------------------------

try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass

if ACCION == "capturar":
    sys.argv = ["captura.py",
                "--port", PUERTO,
                "--clase", CLASE,
                "--sesion", SESION,
                "--lugar", LUGAR,
                "--distancia", str(DISTANCIA),
                "--angulo", str(ANGULO),
                "--velocidad", str(VELOCIDAD),
                "--notas", NOTAS,
                "--segundos", str(SEGUNDOS),
                "--espera", str(ESPERA),
                "--salida", SALIDA]
    runpy.run_path("captura.py", run_name="__main__")
elif ACCION == "ver":
    sys.argv = ["ver_ventana.py", SALIDA, CLASE, str(VER_MODO)]
    runpy.run_path("ver_ventana.py", run_name="__main__")
else:
    print('ACCION debe ser "capturar" o "ver"')
