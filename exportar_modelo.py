# Copyright (c) 2026 Carlos Gabriel Martínez Bravo
# Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
# Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

"""
exportar_modelo.py - Prepara el modelo int8 para la ESP32-S3.
Crea la carpeta prueba_modelo/ con:
  modelo_data.h  el .tflite como arreglo de C
  ref_modelo.h   probabilidades de referencia (calculadas aqui en Python) para la ventana de prueba
  preproc.h, ventana_ref.h  copiados de prueba_preproc/ (para que el sketch los encuentre)
e imprime la cuantizacion de entrada/salida y las operaciones del modelo.

Corre con F5 en la carpeta que contiene dataset/. Necesita modelo_int8.tflite, clases.json,
procesamiento.py y prueba_preproc/ventana_ref.h (ya generado en la etapa 1).
"""
import json
import os
import shutil
import numpy as np
import tensorflow as tf
from procesamiento import espectrograma

CREDITO_C = (
    "// Copyright (c) 2026 Carlos Gabriel Martínez Bravo\n"
    "// Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100\n"
    "// Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.\n\n"
)
MODELO = "modelo_int8.tflite"
CARPETA = "prueba_modelo"
os.makedirs(CARPETA, exist_ok=True)

# 1) La MISMA ventana que uso la prueba de preprocesamiento (se lee de ventana_ref.h)
txt = open(os.path.join("prueba_preproc", "ventana_ref.h")).read()
cuerpo = txt.split("VENTANA[")[1].split("{")[1].split("}")[0]
x = np.array([int(v) for v in cuerpo.split(",")], dtype=np.uint16)
S = espectrograma(x)                                   # (64 frecuencias, 64 tiempos)

# 2) Inferencia de referencia con el interprete de TFLite en Python
it = tf.lite.Interpreter(model_path=MODELO)
it.allocate_tensors()
ent, sal = it.get_input_details()[0], it.get_output_details()[0]
s_in, z_in = ent["quantization"]
s_out, z_out = sal["quantization"]
print(f"Entrada: forma {ent['shape']}, tipo {ent['dtype'].__name__}, escala {s_in:.6f}, punto cero {z_in}")
print(f"Salida:  forma {sal['shape']}, tipo {sal['dtype'].__name__}, escala {s_out:.6f}, punto cero {z_out}")
q = np.clip(np.round(S / s_in) + z_in, -128, 127).astype(np.int8)[None, :, :, None]
it.set_tensor(ent["index"], q)
it.invoke()
prob = (it.get_tensor(sal["index"])[0].astype(np.float32) - z_out) * s_out
clases = json.load(open("clases.json"))
print("Probabilidades de referencia:", dict(zip(clases, np.round(prob, 4))))
try:
    ops = sorted({d["op_name"] for d in it._get_ops_details()})
    print("Operaciones del modelo:", ops)
except Exception as e:
    print("(no pude listar las operaciones:", e, ")")

# 3) Cabeceras de C
datos = open(MODELO, "rb").read()
with open(os.path.join(CARPETA, "modelo_data.h"), "w") as f:
    f.write(CREDITO_C + "#pragma once\n")
    f.write(f"alignas(16) const unsigned char modelo_tflite[] = {{{','.join(str(b) for b in datos)}}};\n")
    f.write(f"const unsigned int modelo_tflite_len = {len(datos)};\n")
with open(os.path.join(CARPETA, "ref_modelo.h"), "w") as f:
    f.write(CREDITO_C + "#pragma once\n")
    f.write(f"#define N_CLASES {len(clases)}\n")
    f.write("static const char* NOMBRES[N_CLASES] = {" + ",".join(f'"{c}"' for c in clases) + "};\n")
    f.write("static const float REF_PROB[N_CLASES] = {" + ",".join(f"{p:.6f}f" for p in prob) + "};\n")
for nombre in ["preproc.h", "ventana_ref.h"]:
    shutil.copy(os.path.join("prueba_preproc", nombre), os.path.join(CARPETA, nombre))
print(f"\nGuardado en {CARPETA}/: modelo_data.h ({len(datos)/1024:.1f} KB), ref_modelo.h, preproc.h, ventana_ref.h")
