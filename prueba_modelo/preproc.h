// Copyright (c) 2026 Carlos Gabriel Martínez Bravo
// Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
// Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

// preproc.h - Preprocesamiento del radar en C. Equivale a procesamiento.py (NumPy):
//   1) quitar la media de la ventana  2) 64 tramos de 256 muestras con salto de 128
//   3) ventana de Hann + FFT, bins 0..63 (0-1.97 kHz)  4) a dB  5) restar la media y dividir entre 20
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <math.h>

#define PP_N       8320
#define PP_NFFT    256
#define PP_HOP     128
#define PP_BINS    64
#define PP_FRAMES  64            // (8320 - 256) / 128 + 1
#define PP_ESCALA_DB 20.0f

static float pp_hann[PP_NFFT];
static float pp_cos[PP_NFFT / 2], pp_sin[PP_NFFT / 2];
static bool  pp_listo = false;

static inline void pp_init(void) {
  if (pp_listo) return;
  const double PI_ = 3.14159265358979323846;
  for (int n = 0; n < PP_NFFT; n++) pp_hann[n] = (float)(0.5 - 0.5 * cos(2.0 * PI_ * n / (PP_NFFT - 1)));  // igual a np.hanning
  for (int k = 0; k < PP_NFFT / 2; k++) {
    pp_cos[k] = (float)cos(2.0 * PI_ * k / PP_NFFT);
    pp_sin[k] = (float)(-sin(2.0 * PI_ * k / PP_NFFT));
  }
  pp_listo = true;
}

// FFT compleja de 256 puntos, radix-2 en sitio
static inline void pp_fft(float *re, float *im) {
  for (int i = 1, j = 0; i < PP_NFFT; i++) {
    int bit = PP_NFFT >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (int len = 2; len <= PP_NFFT; len <<= 1) {
    int paso = PP_NFFT / len;
    for (int i = 0; i < PP_NFFT; i += len) {
      for (int k = 0; k < len / 2; k++) {
        float wr = pp_cos[k * paso], wi = pp_sin[k * paso];
        int a = i + k, b = i + k + len / 2;
        float tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr;        im[a] += ti;
      }
    }
  }
}

// x: PP_N muestras crudas del ADC.  out: PP_BINS*PP_FRAMES floats, orden [frecuencia][tiempo] (como NumPy).
static inline void pp_espectrograma(const uint16_t *x, float *out) {
  pp_init();
  uint32_t suma = 0;
  for (int i = 0; i < PP_N; i++) suma += x[i];
  const float media = (float)((double)suma / PP_N);
  float re[PP_NFFT], im[PP_NFFT];
  double acc = 0;
  for (int f = 0; f < PP_FRAMES; f++) {
    const uint16_t *p = x + f * PP_HOP;
    for (int n = 0; n < PP_NFFT; n++) { re[n] = ((float)p[n] - media) * pp_hann[n]; im[n] = 0.0f; }
    pp_fft(re, im);
    for (int k = 0; k < PP_BINS; k++) {
      float mag = sqrtf(re[k] * re[k] + im[k] * im[k]);
      float db = 20.0f * log10f(mag + 1e-6f);
      out[k * PP_FRAMES + f] = db;
      acc += db;
    }
  }
  const float m = (float)(acc / (PP_BINS * PP_FRAMES));
  for (int i = 0; i < PP_BINS * PP_FRAMES; i++) out[i] = (out[i] - m) / PP_ESCALA_DB;
}
