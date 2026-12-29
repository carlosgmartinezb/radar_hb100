// Copyright (c) 2026 Carlos Gabriel Martínez Bravo
// Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
// Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

// radar_captura.ino  -  ESP32-S3 + HB100 (con LM358)
//
// Muestrea GPIO1 a 8 kHz y envia ventanas de 8320 muestras (1.04 s) por USB.
// El muestreo no se detiene mientras se envia (dos buffers + una tarea de envio).
//
// Arduino IDE:
//   Placa:  ESP32S3 Dev Module
//   Tools > USB CDC On Boot: Enabled   (usa el puerto USB nativo)
//   IMPORTANTE: cierra el Serial Plotter / Monitor Serie antes de correr captura.py
//
// Formato de cada ventana (little-endian):
//   4 bytes  : AA 55 AA 55            (marca de inicio)
//   2 bytes  : N (numero de muestras)
//   4 bytes  : id de ventana (uint32, consecutivo)
//   4 bytes  : micros() al inicio de la ventana (uint32)
//   2*N bytes: muestras (uint16, cuentas del ADC de 12 bits)
//   2 bytes  : checksum = suma de las muestras mod 65536

#include <Arduino.h>

const int      PIN_ADC = 1;                 // GPIO1 (ADC1)
const uint32_t FS      = 8000;              // frecuencia de muestreo (Hz)
const uint32_t TS_US   = 1000000UL / FS;    // 125 us entre muestras
const int      N       = 8320;              // muestras por ventana (1.04 s)

// Envio en trozos pequenos con pausas: evita una rafaga larga de actividad USB justo al inicio
// de cada ventana (esa rafaga parece colarse como un transitorio en la senal).
// El envio completo tarda ~0.4 s, menos que los 1.04 s de una ventana.
const int      CHUNK     = 1024;            // bytes por trozo
const int      PAUSA_MS  = 20;              // pausa entre trozos

static uint16_t bufA[N];
static uint16_t bufB[N];
static uint16_t* const bufs[2] = {bufA, bufB};

struct Frame {
  uint8_t  idx;   // cual buffer esta lleno
  uint32_t id;    // numero de ventana
  uint32_t t0;    // micros() al inicio
};

static QueueHandle_t cola;

// Tarea que envia las ventanas llenas por USB (corre en el nucleo 0)
void tareaEnvio(void*) {
  Frame f;
  for (;;) {
    if (xQueueReceive(cola, &f, portMAX_DELAY) == pdTRUE) {
      uint16_t* b = bufs[f.idx];

      uint32_t suma = 0;
      for (int i = 0; i < N; i++) suma += b[i];
      uint16_t chk = (uint16_t)(suma & 0xFFFF);

      uint8_t h[14];
      h[0] = 0xAA; h[1] = 0x55; h[2] = 0xAA; h[3] = 0x55;
      h[4] = N & 0xFF;
      h[5] = (N >> 8) & 0xFF;
      memcpy(&h[6],  &f.id, 4);
      memcpy(&h[10], &f.t0, 4);

      Serial.write(h, sizeof(h));
      const uint8_t* p = (const uint8_t*)b;
      int restante = N * 2;
      while (restante > 0) {
        int n = (restante < CHUNK) ? restante : CHUNK;
        Serial.write(p, n);
        p += n;
        restante -= n;
        vTaskDelay(pdMS_TO_TICKS(PAUSA_MS));
      }
      Serial.write((uint8_t*)&chk, 2);
    }
  }
}

void setup() {
  Serial.begin(921600);   // con USB CDC el valor es indiferente
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_ADC, ADC_11db);

  cola = xQueueCreate(4, sizeof(Frame));
  xTaskCreatePinnedToCore(tareaEnvio, "envio", 4096, NULL, 1, NULL, 0);
}

// Muestreo: bucle con temporizacion exacta por micros() (nucleo 1)
void loop() {
  static uint32_t proxima = micros();
  static int      cur = 0;       // buffer que se esta llenando
  static int      n = 0;         // muestras ya guardadas en ese buffer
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
