// Copyright (c) 2026 Carlos Gabriel Martínez Bravo
// Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
// Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

// prueba_modelo.ino - Corre el modelo int8 en la ESP32-S3 con la ventana de prueba y lo compara con Python.
// Requiere la libreria "Chirale_TensorFlowLite" (Administrador de bibliotecas).
// Placa: ESP32S3 Dev Module, USB CDC On Boot: Enabled. Monitor Serie a 115200.
// Esta carpeta debe llamarse prueba_modelo y contener: prueba_modelo.ino, preproc.h, ventana_ref.h,
// modelo_data.h y ref_modelo.h (los cuatro ultimos los crea exportar_modelo.py).
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "esp_heap_caps.h"
#include "preproc.h"
#include "ventana_ref.h"
#include "modelo_data.h"
#include "ref_modelo.h"

constexpr size_t ARENA_BYTES = 150 * 1024;   // si AllocateTensors falla, sube este valor
static float espectro[PP_BINS * PP_FRAMES];
static float prob[N_CLASES];
static tflite::AllOpsResolver resolver;
static tflite::MicroInterpreter *interprete = nullptr;
static char estado[160] = "";
static uint32_t t_pre = 0, t_inf = 0;
static float dif_max = 0;
static int cls_esp = -1, cls_ref = -1;
static size_t arena_usada = 0;

static int argmax(const float *v) { int m = 0; for (int i = 1; i < N_CLASES; i++) if (v[i] > v[m]) m = i; return m; }

void setup() {
  Serial.begin(115200);
  const tflite::Model *modelo = tflite::GetModel(modelo_tflite);
  if (modelo->version() != TFLITE_SCHEMA_VERSION) { snprintf(estado, sizeof(estado), "ERROR: version de esquema %d", (int)modelo->version()); return; }
  uint8_t *arena = (uint8_t *)heap_caps_malloc(ARENA_BYTES, MALLOC_CAP_8BIT);
  if (!arena) { snprintf(estado, sizeof(estado), "ERROR: no hay memoria para el arena (%u bytes)", (unsigned)ARENA_BYTES); return; }
  interprete = new tflite::MicroInterpreter(modelo, resolver, arena, ARENA_BYTES);
  if (interprete->AllocateTensors() != kTfLiteOk) { snprintf(estado, sizeof(estado), "ERROR: AllocateTensors fallo (arena insuficiente?)"); return; }
  TfLiteTensor *entrada = interprete->input(0);
  TfLiteTensor *salida = interprete->output(0);
  if (entrada->type != kTfLiteInt8 || salida->type != kTfLiteInt8) { snprintf(estado, sizeof(estado), "ERROR: el modelo no es int8"); return; }

  uint32_t t0 = micros();
  pp_espectrograma(VENTANA, espectro);
  for (int i = 0; i < PP_BINS * PP_FRAMES; i++) {
    long v = lroundf(espectro[i] / entrada->params.scale) + entrada->params.zero_point;
    entrada->data.int8[i] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
  }
  t_pre = micros() - t0;
  t0 = micros();
  if (interprete->Invoke() != kTfLiteOk) { snprintf(estado, sizeof(estado), "ERROR: Invoke fallo"); return; }
  t_inf = micros() - t0;
  for (int c = 0; c < N_CLASES; c++) {
    prob[c] = (salida->data.int8[c] - salida->params.zero_point) * salida->params.scale;
    float d = fabsf(prob[c] - REF_PROB[c]);
    if (d > dif_max) dif_max = d;
  }
  cls_esp = argmax(prob); cls_ref = argmax(REF_PROB);
  arena_usada = interprete->arena_used_bytes();
  snprintf(estado, sizeof(estado), (cls_esp == cls_ref && dif_max < 0.05f) ? "RESULTADO: OK" : "RESULTADO: DIFERENCIA, pega esto en el chat");
}

void loop() {
  Serial.println("--- Prueba del modelo ---");
  Serial.println(estado);
  if (interprete) {
    Serial.printf("Preprocesamiento: %lu us | Inferencia: %lu us | Arena usada: %u bytes\n", (unsigned long)t_pre, (unsigned long)t_inf, (unsigned)arena_usada);
    for (int c = 0; c < N_CLASES; c++) Serial.printf("%-18s ESP32: %.4f | Python: %.4f\n", NOMBRES[c], prob[c], REF_PROB[c]);
    Serial.printf("Diferencia maxima: %.4f | clase ESP32: %s | clase Python: %s\n", dif_max, cls_esp >= 0 ? NOMBRES[cls_esp] : "-", cls_ref >= 0 ? NOMBRES[cls_ref] : "-");
  }
  delay(3000);
}
