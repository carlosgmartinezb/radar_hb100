// Copyright (c) 2026 Carlos Gabriel Martínez Bravo
// Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
// Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

// radar_clasificador.ino - ESP32-S3 + HB100: muestrea a 8 kHz y CLASIFICA cada ventana de 1.04 s en la placa.
//
// El muestreo es el mismo de radar_captura.ino (nucleo 1). En lugar de enviar la ventana por USB,
// una tarea en el nucleo 0 calcula el espectrograma (preproc.h), corre el modelo int8 y escribe una linea CSV
// por ventana en el Monitor Serie (115200). Tambien estima la velocidad radial del objeto (vel_kmh).
//
// Arduino IDE: placa ESP32S3 Dev Module, USB CDC On Boot: Enabled. Libreria: Chirale_TensorFlowLite.
// Esta carpeta debe llamarse radar_clasificador y contener: radar_clasificador.ino, preproc.h,
// modelo_data.h y ref_modelo.h (copialos de la carpeta prueba_modelo).
// OJO: con este firmware captura.py NO funciona; para volver a capturar sube radar_captura.ino.
#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "esp_heap_caps.h"
#include "preproc.h"
#include "modelo_data.h"
#include "ref_modelo.h"      // N_CLASES y NOMBRES (el resto de este archivo no se usa)

const int      PIN_ADC = 1;                 // GPIO1 (ADC1)
const uint32_t FS      = 8000;
const uint32_t TS_US   = 1000000UL / FS;    // 125 us entre muestras
const int      N       = PP_N;              // 8320 muestras por ventana (1.04 s)

constexpr size_t ARENA_BYTES = 150 * 1024;
const float P_MIN = 0.70f;                  // probabilidad minima para contar un evento

static uint16_t bufA[N];
static uint16_t bufB[N];
static uint16_t* const bufs[2] = {bufA, bufB};
static float espectro[PP_BINS * PP_FRAMES];

struct Frame { uint8_t idx; uint32_t id; uint32_t t0; };
static QueueHandle_t cola;

static int idxRuido() {
  for (int c = 0; c < N_CLASES; c++) if (strcmp(NOMBRES[c], "ruido") == 0) return c;
  return -1;
}

void tareaClasificar(void*) {
  const int RUIDO = idxRuido();
  const tflite::Model* modelo = tflite::GetModel(modelo_tflite);
  uint8_t* arena = (uint8_t*)heap_caps_malloc(ARENA_BYTES, MALLOC_CAP_8BIT);
  static tflite::AllOpsResolver resolver;
  tflite::MicroInterpreter* interprete = nullptr;
  if (arena && modelo->version() == TFLITE_SCHEMA_VERSION) {
    interprete = new tflite::MicroInterpreter(modelo, resolver, arena, ARENA_BYTES);
    if (interprete->AllocateTensors() != kTfLiteOk) interprete = nullptr;
  }
  if (!interprete) {
    for (;;) { Serial.println("ERROR: no se pudo iniciar el modelo (memoria o version)"); vTaskDelay(pdMS_TO_TICKS(2000)); }
  }
  TfLiteTensor* entrada = interprete->input(0);
  TfLiteTensor* salida  = interprete->output(0);

  uint32_t contadores[N_CLASES] = {0};
  int prev = RUIDO;

  Serial.print("id,t_us,clase,prob,");
  for (int c = 0; c < N_CLASES; c++) { Serial.print("p_"); Serial.print(NOMBRES[c]); Serial.print(","); }
  Serial.print("desv,ms,f_dopp_hz,vel_kmh,contraste_db");
  for (int c = 0; c < N_CLASES; c++) { Serial.print(",n_"); Serial.print(NOMBRES[c]); }
  Serial.println();

  Frame f;
  for (;;) {
    if (xQueueReceive(cola, &f, portMAX_DELAY) != pdTRUE) continue;
    const uint16_t* b = bufs[f.idx];
    uint32_t t0 = micros();

    // desviacion estandar de la ventana (para comprobar que el piso de ruido es el de siempre)
    double s = 0, s2 = 0;
    for (int i = 0; i < N; i++) { s += b[i]; s2 += (double)b[i] * b[i]; }
    float media = s / N, desv = sqrt(max(0.0, s2 / N - (double)media * media));

    pp_espectrograma(b, espectro);
    for (int i = 0; i < PP_BINS * PP_FRAMES; i++) {
      long v = lroundf(espectro[i] / entrada->params.scale) + entrada->params.zero_point;
      entrada->data.int8[i] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
    }
    if (interprete->Invoke() != kTfLiteOk) { Serial.println("ERROR: Invoke fallo"); continue; }

    float p[N_CLASES]; int mejor = 0;
    for (int c = 0; c < N_CLASES; c++) {
      p[c] = (salida->data.int8[c] - salida->params.zero_point) * salida->params.scale;
      if (p[c] > p[mejor]) mejor = c;
    }
    // Conteo de eventos: se cuenta cuando una clase distinta de ruido aparece con confianza suficiente
    // y la ventana anterior no era de esa misma clase (asi un coche que ocupa 2 ventanas cuenta 1 vez).
    bool seguro = p[mejor] >= P_MIN;
    if (seguro && mejor != RUIDO && mejor != prev) contadores[mejor]++;
    prev = seguro ? mejor : RUIDO;

    float f_hz = 0, v_kmh = 0, contraste = 0;
    int hay_linea = pp_velocidad(espectro, &f_hz, &v_kmh, &contraste);   // velocidad RADIAL (hacia el sensor)

    uint32_t ms = (micros() - t0) / 1000;
    Serial.printf("%lu,%lu,%s,%.3f,", (unsigned long)f.id, (unsigned long)f.t0, NOMBRES[mejor], p[mejor]);
    for (int c = 0; c < N_CLASES; c++) Serial.printf("%.3f,", p[c]);
    Serial.printf("%.1f,%lu,", desv, (unsigned long)ms);
    if (mejor != RUIDO && hay_linea) Serial.printf("%.0f,%.1f,", f_hz, v_kmh); else Serial.print("NA,NA,");
    Serial.printf("%.1f", contraste);
    for (int c = 0; c < N_CLASES; c++) Serial.printf(",%lu", (unsigned long)contadores[c]);
    Serial.println();
    if (ms > 1000) Serial.println("AVISO: el procesamiento tardo mas que una ventana, se pueden perder ventanas");
  }
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_ADC, ADC_11db);
  cola = xQueueCreate(2, sizeof(Frame));
  xTaskCreatePinnedToCore(tareaClasificar, "clasif", 20480, NULL, 1, NULL, 0);
}

// Muestreo: bucle con temporizacion exacta por micros() (nucleo 1) - igual que radar_captura.ino
void loop() {
  static uint32_t proxima = micros();
  static int      cur = 0;
  static int      n = 0;
  static uint32_t id = 0;
  static uint32_t t0 = 0;

  if (n == 0) t0 = micros();
  proxima += TS_US;
  while ((int32_t)(micros() - proxima) < 0) {}
  bufs[cur][n++] = analogRead(PIN_ADC);

  if (n == N) {
    Frame f = { (uint8_t)cur, id++, t0 };
    xQueueSend(cola, &f, 0);   // si la cola esta llena se pierde la ventana
    cur ^= 1;
    n = 0;
  }
}
