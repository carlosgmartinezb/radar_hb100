// Copyright (c) 2026 Carlos Gabriel Martínez Bravo
// Proyecto Radar HB100 - https://github.com/carlosgmartinezb/radar_hb100
// Licencia: ver el archivo LICENSE del repositorio. Se requiere atribución.

#pragma once
#define N_CLASES 4
static const char* NOMBRES[N_CLASES] = {"automovil","persona","persona_corriendo","ruido"};
static const float REF_PROB[N_CLASES] = {0.000000f,0.000000f,0.996094f,0.000000f};
