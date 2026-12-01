# Detección de Anomalías en Telemetría Satelital: MLP vs. LSTM + EWMA

Trabajo Final de la asignatura **Inteligencia Computacional** — Facultad de Ingeniería y Ciencias Hídricas (FICH), Universidad Nacional del Litoral (UNL).

**Autores:** J. Agustín Barbero y Conrado F. Ciorciari  
**Documentación:** [Informe Final (PDF)](docs/Informe_Final.pdf) · [Presentación de Defensa](docs/Presentacion_Defensa_TP.pptx)

---

## Resumen del Proyecto

La supervisión de satélites en órbita depende exclusivamente de su telemetría. Los sistemas tradicionales de alerta por **umbrales fijos** (*out-of-limits*) fallan ante anomalías sutiles que alteran el ciclo térmico periódico sin salirse del rango normal de temperatura.

En este proyecto se implementa y evalúa un **esquema predictivo semi-supervisado** entrenado únicamente con datos sanos del conjunto real **ESA Anomaly Dataset (`ESA-Mission1`, 2004–2005)**, con el objetivo de responder una pregunta concreta:

> **¿Se justifica la complejidad de una red recurrente (LSTM) o alcanza con un Perceptrón Multicapa (MLP) clásico con retardos temporales + filtrado EWMA?**

### Enfoque Metodológico
1. **Preprocesamiento:** Alineación de 6 canales térmicos acoplados (`channel_41`–`46`) y 1 canal eléctrico de contexto (`channel_1`) en una grilla de 90 s (`701.760` instantes), escalado (*z-score* / *min-max*) calculado únicamente sobre `Train` sano y partición estrictamente cronológica (`Train` / `Val` / `Test`).
2. **Ventanas temporales:** Mediante autocorrelación se identificó el ciclo térmico dominante (33 pasos ≈ 50 min), fijando una ventana histórica de $L = 80$ pasos (2 horas).
3. **Dos modelos predictivos:**
   - **MLP con retardos (implementado desde cero en NumPy):** arquitectura `63 → 16 → 6` (9 retardos equiespaciados × 7 canales), activación sigmoidea bipolar, entrada de sesgo $x_0 = -1$ y retropropagación patrón por patrón.
   - **LSTM apilada (PyTorch):** 2 capas recurrentes de 64 unidades ocultas + salida lineal de 6 canales procesando la secuencia completa de 80 pasos.
4. **Filtrado y decisión:** A los residuos absolutos medios $e_t$ se les aplica un filtro recursivo **EWMA** ($\alpha = 0,05$) y un umbral estadístico calibrado en validación ($U = \mu_0 + 3\sigma_0 = 0,3468$).

---

## Resultados Principales

Evaluación sobre los **495.408 instantes** del conjunto de prueba (17 meses, 14 eventos catalogados por la ESA) frente a una línea de base tradicional de umbrales fijos ($\pm 2\sigma$):

| Modelo / Método | MSE (Val) | Falsas alarmas (FP) | Fallas omitidas (FN) | Precisión | Sensibilidad | F1-Score | Cobertura falla sutil (`id_96`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Umbral fijo ±2σ) | — | 10.137 | 454 | 44,93 % | 94,80 % | 60,97 % | 54,1 % |
| MLP sin EWMA | 0,0718 | 38.067 | 726 | 17,36 % | 91,68 % | 29,20 % | 3,0 % |
| MLP con EWMA ($\alpha = 0,05$) | 0,0718 | 3.025 | 867 | 72,20 % | 90,06 % | 80,15 % | 5,6 % |
| LSTM sin EWMA | **0,0472** | 7.752 | **258** | 52,20 % | **97,04 %** | 67,89 % | 66,4 % |
| **LSTM con EWMA ($\alpha = 0,05$)** | **0,0472** | **1.101** | 285 | **88,46 %** | 96,73 % | **92,41 %** | **74,5 %** |

### Conclusión clave
- El **filtrado EWMA** es determinante en ambos modelos para suprimir picos transitorios de ruido.
- Para **fallas abruptas severas** (`id_10`, `id_101`, `id_102`, `id_103`, `id_1`), el **MLP + EWMA** detecta el **100 %** de los instantes con un modelo liviano y simple (`F1 = 80,15 %`).
- Para **anomalías sutiles dentro de rango** (como `id_96`, 21,5 h de duración), la memoria recurrente de la **LSTM + EWMA** marca la diferencia: cubre **13 veces más instantes** (`74,5 %` vs. `5,6 %`), reduce las falsas alarmas a casi un tercio (`1.101` vs. `3.025`) y alcanza **`F1 = 92,41 %`**.

### Gráficos de Resultados

![Comparación de matrices de confusión y métricas](figuras/fig11_matriz_confusion_y_metricas.png)

![Sensibilidad al factor de suavizado EWMA alpha](figuras/fig_ewma_variacion_alpha.png)

![Detección sincronizada en anomalía sutil vs severa](figuras/fig13_panel_sincronizado_resultados.png)

---

## Estructura del Repositorio

```text
deteccion-anomalias-satelitales/
├── codigo/
│   ├── paso1_datos.py           # Lectura ESA-Mission1, alineación a 90 s y partición cronológica
│   ├── ventanas.py              # Utilidades para construcción de ventanas deslizantes sin huecos
│   ├── paso2_ventanas.py        # Autocorrelación (L=80), escalado y generación de índices
│   ├── modelo.py                # Definición de la arquitectura LSTM en PyTorch
│   ├── paso3_entrenar_lstm.py   # Entrenamiento LSTM con early stopping en GPU/CPU
│   ├── paso4_prediccion.py      # Inferencia en Val/Test y cálculo de residuos
│   ├── paso5_ewma.py            # Filtro recursivo EWMA y umbral adaptativo
│   ├── paso_mlp.py              # MLP con retardos implementado desde cero en NumPy
│   └── paso6_metricas.py        # Baseline, matrices de confusión, métricas y gráficos finales
├── docs/
│   ├── Informe_Final.pdf
│   └── Presentacion_Defensa_TP.pptx
├── figuras/                     # Figuras principales incluidas en el informe
├── requirements.txt
└── README.md
```

---

## Cómo Reproducir los Experimentos

1. **Clonar el repositorio e instalar dependencias:**
   ```bash
   git clone https://github.com/aguusb/deteccion-anomalias-satelitales.git
   cd deteccion-anomalias-satelitales
   pip install -r requirements.txt
   ```
2. **Descargar el dataset:**
   Descargar `ESA-Mission1` desde [Zenodo (ESA Anomaly Dataset)](https://zenodo.org/records/15237121) y ubicarlo en `ESA-Mission1/ESA-Mission1/` en la raíz del proyecto.
3. **Ejecutar el pipeline en orden:**
   ```bash
   python codigo/paso1_datos.py
   python codigo/paso2_ventanas.py
   python codigo/paso3_entrenar_lstm.py
   python codigo/paso4_prediccion.py
   python codigo/paso5_ewma.py
   python codigo/paso_mlp.py
   python codigo/paso6_metricas.py
   ```