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


// ---------------------------------------------------------------------------------------------
// Velocidad radial a partir de la linea Doppler del espectrograma normalizado (salida de pp_espectrograma).
//   f_d = 2 v f0 / c  ->  v = f_d * c / (2 f0)   (v = velocidad RADIAL: la componente hacia el sensor)
// Se promedia la potencia en el tiempo y se divide entre el perfil del ruido de reposo (si existe perfil_ruido.h) (una linea persistente se acumula, el ruido se promedia) y se toma el pico.
// Se ignoran: bins < PP_BIN_MIN (ruido de baja frecuencia) y bins 31-33 (linea fija de ~1 kHz del sistema,
// que equivale a un punto ciego de unos 49-53 km/h).
#if defined(__has_include)
#  if __has_include("perfil_ruido.h")
#    include "perfil_ruido.h"      // lo genera calibrar_velocidad.py (define PP_TIENE_PERFIL y PP_PERFIL_RUIDO)
#  endif
#endif
#define PP_BIN_MIN          2
#define PP_BIN_EXCL_A       31
#define PP_BIN_EXCL_B       33
#define PP_F_BIN_HZ         31.25f           // FS / NFFT
#define PP_F0_HZ            10.525e9         // portadora nominal del HB100 (varia de un modulo a otro)
#define PP_C_MS             299792458.0
#define PP_CONTRASTE_MIN_DB 3.0f             // pico / mediana minimo para aceptar que hay una linea

// Devuelve 1 si hay una linea clara (contraste >= PP_CONTRASTE_MIN_DB). Siempre llena los tres valores.
static inline int pp_velocidad(const float *S, float *f_hz, float *v_kmh, float *contraste_db) {
  float P[PP_BINS];
  for (int k = 0; k < PP_BINS; k++) {
    float s = 0.0f;
    for (int f = 0; f < PP_FRAMES; f++) s += expf(4.605170186f * S[k * PP_FRAMES + f]);   // S en unidades de 20 dB: potencia = 10^(2 S)
    P[k] = s / PP_FRAMES;
#ifdef PP_TIENE_PERFIL
    P[k] /= PP_PERFIL_RUIDO[k];        // "blanquea": el ruido real tiene mucha mas energia en bajas frecuencias
#endif
  }
  int kp = -1; float pmax = -1.0f;
  float val[PP_BINS]; int nv = 0;
  for (int k = PP_BIN_MIN; k < PP_BINS; k++) {
    if (k >= PP_BIN_EXCL_A && k <= PP_BIN_EXCL_B) continue;
    val[nv++] = P[k];
    if (P[k] > pmax) { pmax = P[k]; kp = k; }
  }
  for (int i = 1; i < nv; i++) { float x = val[i]; int j = i - 1; while (j >= 0 && val[j] > x) { val[j + 1] = val[j]; j--; } val[j + 1] = x; }   // mediana
  float med = val[nv / 2];
  *contraste_db = 10.0f * log10f(pmax / med);
  float num = 0.0f, den = 0.0f;
  for (int k = kp - 1; k <= kp + 1; k++) {
    if (k < PP_BIN_MIN || k >= PP_BINS || (k >= PP_BIN_EXCL_A && k <= PP_BIN_EXCL_B)) continue;
    num += k * P[k]; den += P[k];
  }
  *f_hz = (num / den) * PP_F_BIN_HZ;
  *v_kmh = (float)(*f_hz * PP_C_MS / (2.0 * PP_F0_HZ) * 3.6);
  return *contraste_db >= PP_CONTRASTE_MIN_DB;
}
