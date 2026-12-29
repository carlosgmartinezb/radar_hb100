// Copyright (c) 2026 Carlos Gabriel Martínez Bravo
// Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
// Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

// prueba_preproc.ino - Compara el preprocesamiento en C (preproc.h) contra la referencia de Python.
// Arduino IDE: Placa ESP32S3 Dev Module, Tools > USB CDC On Boot: Enabled. Abre el Monitor Serie a 115200.
// Esta carpeta debe llamarse prueba_preproc y contener: prueba_preproc.ino, preproc.h, ventana_ref.h
#include "preproc.h"
#include "ventana_ref.h"

static float salida[PP_BINS * PP_FRAMES];
static uint32_t dt_us = 0;
static float err_max = 0, err_med = 0;
static int i_max = 0;

void setup() {
  Serial.begin(115200);
  uint32_t t = micros();
  pp_espectrograma(VENTANA, salida);
  dt_us = micros() - t;
  double suma = 0;
  for (int i = 0; i < PP_BINS * PP_FRAMES; i++) {
    float e = fabsf(salida[i] - REF[i]);
    suma += e;
    if (e > err_max) { err_max = e; i_max = i; }
  }
  err_med = (float)(suma / (PP_BINS * PP_FRAMES));
}

void loop() {
  Serial.println("--- Prueba de preprocesamiento ---");
  Serial.printf("Tiempo de calculo: %lu us\n", (unsigned long)dt_us);
  Serial.printf("Error maximo: %.6f (frecuencia %d, tiempo %d) | error medio: %.6f\n",
                err_max, i_max / PP_FRAMES, i_max % PP_FRAMES, err_med);
  Serial.printf("salida[0..4]: %.4f %.4f %.4f %.4f %.4f\n", salida[0], salida[1], salida[2], salida[3], salida[4]);
  Serial.printf("   REF[0..4]: %.4f %.4f %.4f %.4f %.4f\n", REF[0], REF[1], REF[2], REF[3], REF[4]);
  Serial.println(err_max < 0.01f ? "RESULTADO: OK" : "RESULTADO: DIFERENCIA, pega esto en el chat");
  delay(3000);
}
