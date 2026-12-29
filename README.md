# Radar Doppler HB100 + ESP32-S3: clasificación de objetos en el borde

Sistema que detecta y clasifica **automóviles, personas caminando y personas corriendo** con un módulo radar Doppler HB100 y una ESP32-S3. El procesamiento y una red neuronal convolucional pequeña (TensorFlow Lite Micro, int8) corren **dentro de la placa**; además estima la **velocidad radial** del objeto. Una laptop solo registra los resultados y los muestra en un panel de Shiny.

> Proyecto universitario (materia de Aprendizaje y Clasificación Automática, UASLP, Facultad de Ciencias).
> Autor: _Carlos Gabriel Martínez Bravo_.

## Qué hace

1. La ESP32-S3 muestrea la señal del HB100 a 8 kHz (ADC de 12 bits) en ventanas de 1.04 s (8320 muestras).
2. Calcula un espectrograma de 64 × 64 (0 a 1.97 kHz) y lo clasifica en `automovil`, `persona`, `persona_corriendo` o `ruido`.
3. Cuenta eventos y estima la velocidad radial a partir de la frecuencia Doppler.
4. `registrar_campo.py` guarda cada ventana en un CSV y las marcas manuales de lo que realmente pasó; `evaluar_campo.py` compara ambas y genera la matriz de confusión de eventos.

```
HB100 -> amplificador -> ADC ESP32-S3 (8 kHz) -> espectrograma -> CNN int8 -> clase + velocidad
                                                                      |
                                              USB (texto CSV) -> registrar_campo.py -> campo/*.csv
                                                                      |                    |
                                                          marcas con el teclado     app_shiny_radar (tiempo real)
                                                                      |
                                                              evaluar_campo.py -> matriz de confusión
```

## Hardware

| Elemento | Detalle |
|---|---|
| Radar | Módulo HB100, portadora nominal 10.525 GHz (varía de un módulo a otro) |
| Acondicionamiento | Amplificador analógico entre el HB100 y el ADC _(agregar esquema en `docs/`)_ |
| Microcontrolador | ESP32-S3 (N16R8: 16 MB de flash, 8 MB de PSRAM), ADC1 en GPIO1, atenuación 11 dB |
| Muestreo | 8 kHz, 12 bits, ventanas de 8320 muestras (1.04 s) |

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `radar_captura/` | Firmware que envía las ventanas crudas por USB (para armar el dataset) |
| `captura.py`, `lanzar.py`, `ver_ventana.py` | Captura de datos con etiqueta y vista rápida de la última ventana |
| `preparar_dataset.py` | Reetiqueta por energía y separa train/val/test **por captura** |
| `procesamiento.py` | Preprocesamiento (espectrograma); es el mismo cálculo que corre la ESP32 |
| `entrenar.py` | Entrena la CNN y exporta `modelo.keras` y los `.tflite` |
| `exportar_modelo.py`, `generar_referencia.py` | Generan los `.h` para la placa y las referencias de prueba |
| `calibrar_velocidad.py` | Mide el perfil del ruido de reposo (`perfil_ruido.h`) y revisa las velocidades |
| `ver_espectrogramas.py`, `espectro_reposo.py` | Análisis visual del dataset y del ruido de cada sesión |
| `prueba_preproc/`, `prueba_modelo/` | Sketches que comparan la placa contra Python (preprocesamiento y modelo) |
| `radar_clasificador/` | **Firmware final**: muestrea, clasifica y estima la velocidad |
| `registrar_campo.py`, `evaluar_campo.py` | Registro de la prueba de campo, marcas con teclado y evaluación |
| `app_shiny_radar/` | Panel en tiempo real (R, paquete `shiny`) |
| `dataset/` | `metadata.csv` y `etiquetas_finales.csv`. Los `.npy` están en la sección Releases |
| `modelo.keras`, `modelo_float.tflite`, `modelo_int8.tflite`, `clases.json` | Modelo entrenado |
| `docs/` | Figuras y notas |

## Dataset

Cada ventana es un `.npy` de 8320 cuentas crudas del ADC (`uint16`), con una fila en `dataset/metadata.csv` (clase, sesión, lugar, estadísticos, hora).

- **Geometría de captura:** el objeto viene hacia el sensor, con un ángulo de unos 15° como máximo y pasando a 1 a 4 m.
- **Tamaño:** 1 472 ventanas únicas. En una pasada el objeto ocupa 1 o 2 ventanas y el resto es reposo, así que `preparar_dataset.py` reetiqueta como `ruido` las ventanas sin energía de objeto.

| Etiqueta final | train | val | test |
|---|---:|---:|---:|
| automovil | 48 | 13 | 13 |
| persona | 255 | 50 | 56 |
| persona_corriendo | 85 | 19 | 16 |
| ruido | 531 | 102 | 107 |

Otras 177 ventanas de automóvil de baja energía se **descartan**, porque pueden contener coches débiles y no se deben etiquetar como ruido. Los datos crudos (`.npy`, unos 25 MB) se descargan de **Releases** (`dataset.zip`) y se descomprimen en `dataset/`.

## Cómo reproducirlo

Requisitos: Python 3.11, `pip install -r requirements.txt`, Arduino IDE con el núcleo ESP32 (probado con 3.3.12) y la librería **Chirale_TensorFlowLite**; R con `shiny` para el panel.

```bash
python preparar_dataset.py          # dataset/etiquetas_finales.csv
python entrenar.py                  # modelo.keras, modelo_*.tflite, clases.json
python generar_referencia.py        # prueba_preproc/ventana_ref.h
python exportar_modelo.py           # prueba_modelo/modelo_data.h, ref_modelo.h, ...
python calibrar_velocidad.py        # radar_clasificador/perfil_ruido.h
```

Copia `modelo_data.h` y `ref_modelo.h` de `prueba_modelo/` a `radar_clasificador/`, abre `radar_clasificador/radar_clasificador.ino` (placa **ESP32S3 Dev Module**, **USB CDC On Boot: Enabled**) y súbelo. Para capturar datos nuevos usa `radar_captura/radar_captura.ino` y `lanzar.py`.

**Prueba de campo** (desde una terminal, no Spyder, porque lee teclas sin Enter):

```bash
python registrar_campo.py                         # teclas: a coche, p persona, c corriendo, o otro, z deshacer, q terminar
python evaluar_campo.py campo/ventanas_<sesion>_<fecha>.csv
Rscript -e 'shiny::runApp("app_shiny_radar")'     # panel en vivo (opcional)
```

Se marca la tecla cuando el objeto va a la mitad de su recorrido frente al sensor, y siempre lo que se ve pasar, no lo que muestra la pantalla.

## Modelo y resultados

CNN con tres bloques Conv-BatchNorm-ReLU-MaxPool (16, 32 y 48 filtros), promedio global, dropout 0.3 y capa densa de 4 salidas: **19 252 parámetros** (modelo int8 de 26.8 KB). Se entrena con 600 ventanas por clase, completando con copias aumentadas (ruido blanco, desplazamiento en el tiempo y máscaras de tiempo). La entrada se estandariza restando la media en dB de cada ventana.

| | Exactitud | F1 macro |
|---|---:|---:|
| Validación | 0.946 | 0.953 |
| Test | 0.974 | 0.971 |

Test: automóvil 13/13, persona 53/56, persona corriendo 15/16, ruido 106/107. **Son resultados internos**: el test tiene pocas ventanas (13 y 16 en las clases menos frecuentes) y excluye las ventanas dudosas.

**En la ESP32-S3:** preprocesamiento 35 ms + inferencia 464 ms por ventana de 1.04 s, arena de TFLite Micro de 84 KB, programa de 626 KB (47 % de la flash). Las probabilidades de la placa coinciden con las de Python.

### Resultados de campo

| Clase | Pasadas reales | Detectadas | Falsos positivos | Precisión | Sensibilidad |
|---|---:|---:|---:|---:|---:|
| automovil |21|15|1|0.94|0.71|
| persona |21|16|7|0.70|0.76|
| persona_corriendo |20|17|2|0.90|0.85|

Los eventos se cuentan de dos formas y se reportan ambas: la regla de la placa (probabilidad de 0.70 o más) y una regla por **corridas** (grupo de ventanas seguidas con objeto, clase por votación). Los parámetros de la segunda se fijaron antes de la prueba de campo y no se ajustaron con sus resultados.

## Velocidad radial

La frecuencia Doppler se convierte en velocidad radial:

$$v_r = \frac{f_d\,c}{2\,f_0}$$

donde $v_r$ es la velocidad radial, $f_d$ la frecuencia Doppler, $c$ la velocidad de la luz y $f_0 \approx 10.525$ GHz la frecuencia de la portadora. Se toma el pico del espectro promediado en el tiempo y dividido entre el perfil del ruido de reposo. Cada bin de 31.25 Hz equivale a unos 1.6 km/h y el máximo medible es de unos 100 km/h.

Límites: mide solo la componente hacia el sensor (con 15° la subestima como máximo un 3.4 %), no se miden velocidades menores a unos 3 km/h, hay un punto ciego de unos 49 a 53 km/h por una línea fija de 1 kHz del sistema, y $f_0$ varía de un HB100 a otro. En el dataset las medianas son 4.5 km/h (persona), 9.7 km/h (corriendo) y 22.4 km/h (automóvil); es una comprobación de plausibilidad, **no una validación**.

## Limitaciones conocidas

- Dos lugares de captura con distinto piso de ruido (unos 5 a 6 dB de diferencia): ruido y persona caminando en uno con wifi 5G cerca; automóvil y persona corriendo en otro sin él. El piso se puede confundir con la clase; se mitiga con normalización por ventana y ruido aleatorio al entrenar.
- Persona caminando solo se grabó en el sitio ruidoso.
- Automóvil tiene solo 74 ventanas activas de 47 pasadas.
- El modelo no tiene clase "otro": motos, bicis o ropa moviéndose cerca se asignan a la clase más parecida. Pasar a pocos centímetros del sensor queda fuera de lo entrenado (1 a 4 m).
- El `frame_id` de la placa se reinicia en cada arranque. Si se reutiliza el mismo `--sesion`, un `.npy` nuevo puede sobrescribir a uno anterior. Hay que cambiar el nombre de sesión en cada corrida.

## Agradecimientos

A Jared Francisco Moreno Sánchez, por acompañar y apoyar en las pruebas de campo y en la recolección de muestras.

## Cómo citar

Si usas este proyecto en un trabajo, producto o publicación, da crédito así:

> Carlos Gabriel Martínez Bravo, *Radar Doppler HB100 + ESP32-S3:
> clasificación de objetos en el borde*, 2026.
> https://github.com/carlosgmartinezb/radar_hb100

También puedes usar el botón **Cite this repository** de GitHub, generado
desde el archivo `CITATION.cff`.

## Licencia

El proyecto se publica bajo la licencia del archivo `LICENSE`: uso académico, personal y de investigación gratuito con atribución, y uso comercial gratuito hasta USD $50,000 de ingresos acumulados por producto. Por encima de ese umbral aplica una regalía del 5% sobre los ingresos excedentes, o una licencia comercial negociada.

Para licencias comerciales, avisos o colaboración en proyectos que impliquen este trabajo, contacta a Carlos Gabriel Martínez Bravo en carlosgmartinezb@gmail.com. Si es necesario, puedo colaborar directamente en la integración, adaptación o desarrollo de lo que implique el proyecto, sujeto a acuerdo entre las partes.
