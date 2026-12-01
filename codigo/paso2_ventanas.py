"""
TP Final - Etapa 2: Normalizacion y ventanas deslizantes.

Que hace este script:
  1. Carga la tabla alineada de la Etapa 1 (datos_alineados.pkl).
  2. Elige el largo de ventana L mirando el ciclo dominante de la senal (autocorrelacion).
  3. Escala los canales usando SOLO datos sanos de Train.
  4. Decide que instantes pueden ser "instante a predecir" en cada conjunto
     (descartando ventanas que pisan huecos, y en Train/Val tambien anomalias).
  5. Arma X_train, y_train, X_val, y_val y verifica sus dimensiones.
  6. Grafica un ejemplo de ventana para ver exactamente que recibe la red.
  7. Guarda todo lo necesario para las Etapas 3 y 4.

Salidas (TP Final/datos_procesados/ventanas/):
  - matriz_escalada.npy         (N, 7) datos escalados (con NaN en los huecos)
  - idx_train.npy / idx_val.npy / idx_test.npy   instantes t validos por conjunto
  - config_ventanas.json        L, canales y parametros del escalado
  - fig3_autocorrelacion.png, fig4_ejemplo_ventana.png
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ventanas import indices_validos, armar_ventanas

# ---------------------------------------------------------------------------
# 0) CONFIGURACION
# ---------------------------------------------------------------------------
DIR_CODIGO = os.path.dirname(os.path.abspath(__file__))
DIR_DATOS = os.path.join(os.path.dirname(DIR_CODIGO), "datos_procesados")
DIR_SALIDA = os.path.join(DIR_DATOS, "ventanas")
os.makedirs(DIR_SALIDA, exist_ok=True)

CANALES_TARGET = [f"channel_{i}" for i in range(41, 47)]
CANAL_CONTEXTO = "channel_1"
CANALES = CANALES_TARGET + [CANAL_CONTEXTO]   # orden de columnas: 6 target + contexto
N_TARGET = len(CANALES_TARGET)

L = 80   # largo de la historia (se justifica con la autocorrelacion del punto 2:
         # el ciclo dominante dura 33 pasos, asi que 80 pasos ven ~2.4 ciclos completos)


# ---------------------------------------------------------------------------
# 1) CARGA
# ---------------------------------------------------------------------------
datos = pd.read_pickle(os.path.join(DIR_DATOS, "datos_alineados.pkl"))
print(f"Tabla cargada: {datos.shape[0]:,} instantes")

# Filas "sanas de Train": las unicas que pueden usarse para aprender
# cualquier cosa (escalado incluido). Se excluye el instante de id_93.
sanas_train = (datos["conjunto"] == "train") & ~datos["hueco"] & ~datos["anomalia"]


# ---------------------------------------------------------------------------
# 2) ELECCION DE L: ¿CADA CUANTO SE REPITE LA SENAL?
# ---------------------------------------------------------------------------
# La autocorrelacion mide cuanto se parece la senal a si misma desplazada
# 'lag' pasos. Si tiene un pico en lag = P, la senal se repite cada P pasos.
x = datos.loc[sanas_train, "channel_41"].values[:20000]
x = x - x.mean()
ac = np.correlate(x, x, mode="full")[len(x) - 1:] # Calcula la autocorrelacion de la senal
ac = ac / ac[0] # Normaliza la autocorrelacion
MAX_LAG = 300 # Longitud maxima de la autocorrelacion
# El primer pico despues de que la autocorrelacion se vuelve negativa es el periodo
primer_negativo = int(np.argmax(ac < 0)) # Posicion del primer valor negativo
periodo = primer_negativo + int(np.argmax(ac[primer_negativo:MAX_LAG])) # Posicion del primer pico despues del primer valor negativo
print(f"\n=== 2) Ciclo dominante: {periodo} pasos = {periodo*90/60:.0f} min "
      f"-> L = {L} pasos = {L*90/60:.0f} min ({L/periodo:.1f} ciclos)")

plt.figure(figsize=(10, 3.5))
plt.plot(ac[:MAX_LAG])
plt.axvline(periodo, color="red", ls="--", label=f"periodo = {periodo} pasos")
plt.axvline(L, color="green", ls="--", label=f"L elegido = {L}")
plt.xlabel("lag (pasos de 90 s)")
plt.ylabel("autocorrelacion")
plt.title("Autocorrelacion de channel_41 (Train)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(DIR_SALIDA, "fig3_autocorrelacion.png"), dpi=120)


# ---------------------------------------------------------------------------
# 3) ESCALADO (ajustado SOLO con filas sanas de Train)
# ---------------------------------------------------------------------------
# ¿Por que escalar si ya esta entre 0 y 1? Porque la informacion util es
# chiquita: ch41 vale ~0.81 y oscila apenas +-0.005. Para la red seria una
# entrada casi constante. Al escalar, esa oscilacion pasa a valer +-1.
#
# - Canales 41-46: estandarizacion (z-score)  z = (x - media) / desvio
# - Canal 1: esta CONSTANTE el 99.96% del tiempo (desvio ~0.0001). Un z-score
#   dividiria por casi cero y sus picos valdrian ~100. Usamos min-max:
#   z = (x - min) / (max - min), que lo deja en [0, 1] dentro de Train.
#
# Las medias/desvios/min/max se calculan SOLO con Train sano. Si usaramos
# Test estariamos "espiando" el futuro (data leakage).
print("\n=== 3) Escalado ===")
escalado = {}
matriz = np.empty((len(datos), len(CANALES)), dtype=np.float32)
for j, c in enumerate(CANALES): # Itera sobre los canales
    ref = datos.loc[sanas_train, c]  # calculamos los parametros con train sano
    if c == CANAL_CONTEXTO:   # canal 1 esta constante casi todo el tiempo
        a, b = float(ref.min()), float(ref.max() - ref.min())
        metodo = "minmax" # si usamos z-score dividiria por casi cero, por eso usamos min-max
    else:
        a, b = float(ref.mean()), float(ref.std())
        metodo = "zscore"
    escalado[c] = {"metodo": metodo, "centro": a, "escala": b} # guardamos los parametros del escalado para despues poder aplicar el mismo escalado a los datos de val y test
    matriz[:, j] = (datos[c].values - a) / b # la matriz queda con NaN en los huecos
    print(f"{c:>11}: {metodo:6} centro={a:.5f} escala={b:.6f} | "
          f"Train -> [{matriz[sanas_train.values, j].min():6.2f}, "
          f"{matriz[sanas_train.values, j].max():6.2f}] | "
          f"Test -> [{np.nanmin(matriz[(datos['conjunto'] == 'test').values, j]):7.2f}, "
          f"{np.nanmax(matriz[(datos['conjunto'] == 'test').values, j]):7.2f}]")

# Calculamos el escalado una sola vez, utilizando Train sano, y después aplicamos esa misma transformación a toda la serie temporal.

# ---------------------------------------------------------------------------
# 4) INSTANTES VALIDOS POR CONJUNTO
# ---------------------------------------------------------------------------
# Regla: la ventana [t-L ... t] no puede pisar ningun hueco (NaN).
# En Train y Val ademas no puede pisar anomalias: la red solo debe ver
# comportamiento NORMAL. En Test SI se permiten anomalias (es lo que queremos detectar).
#
# El conjunto se decide por el instante t a predecir; la historia puede venir
# del periodo anterior (ej: las primeras ventanas de Val usan el final de Train,
# lo cual es legitimo porque es pasado).
print(f"\n=== 4) Ventanas validas (L = {L}) ===")
conj = datos["conjunto"].values
hueco = datos["hueco"].values
anom = datos["anomalia"].values

idx_limpio = indices_validos(hueco | anom, L)     # contiene todos los instantes que pueden usarse para train o val
idx_sin_hueco = indices_validos(hueco, L)         # contiene todos los instantes que pueden usarse para test

idx = {
    "train": idx_limpio[conj[idx_limpio] == "train"], 
    "val": idx_limpio[conj[idx_limpio] == "val"],
    "test": idx_sin_hueco[conj[idx_sin_hueco] == "test"],
}
# deja indexado por conjunto los instantes validos
for nombre, ind in idx.items():
    total = (conj == nombre).sum() # cantidad de instantes en cada conjunto
    print(f"{nombre:>5}: {len(ind):>7,} ventanas de {total:>7,} instantes "
          f"({total - len(ind):,} descartados)") # cantidad de ventanas y de instantes descartados
    np.save(os.path.join(DIR_SALIDA, f"idx_{nombre}.npy"), ind) # guardamos los indices de train, val y test
# El resultado de esta parte es idx, un diccionario con los instantes válidos que se utilizarán posteriormente 
# para construir las entradas y salidas de la red.


# ---------------------------------------------------------------------------
# 5) ARMADO DE TENSORES 3D Y VERIFICACION
# ---------------------------------------------------------------------------
print("\n=== 5) Tensores ===")
X_train, y_train = armar_ventanas(matriz, idx["train"], L, N_TARGET)
X_val, y_val = armar_ventanas(matriz, idx["val"], L, N_TARGET)

for nombre, X, y in [("train", X_train, y_train), ("val", X_val, y_val)]:
    print(f"X_{nombre}.shape = {X.shape}  (muestras, L, canales) | "
          f"y_{nombre}.shape = {y.shape}  (muestras, canales target) | "
          f"{X.nbytes/1e6:.0f} MB")
"""
# Chequeos automaticos: si algo esta mal armado, el script se detiene aca
assert not np.isnan(X_train).any() and not np.isnan(X_val).any(), "Hay NaN en X"
i, t = 1234, idx["train"][1234]
assert np.allclose(X_train[i, -1], matriz[t - 1]), "La ultima fila de X no es t-1"
assert np.allclose(X_train[i, 0], matriz[t - L]), "La primera fila de X no es t-L"
assert np.allclose(y_train[i], matriz[t, :N_TARGET]), "y no es la fila t (target)"
print("Chequeos OK: sin NaN, X = filas [t-L, t-1], y = fila t de los 6 target")

# El Test NO se arma aca: serian ~500.000 x 80 x 7 floats (~1.1 GB).
# Guardamos la matriz y los indices; la Etapa 4 lo arma por partes.
print(f"(Test: {len(idx['test']):,} ventanas, se arman por lotes en la Etapa 4)")


# ---------------------------------------------------------------------------
# 6) GRAFICO: ¿QUE VE LA RED EN UNA MUESTRA?
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(len(CANALES), 1, figsize=(12, 11), sharex=True)
pasos = np.arange(-L, 0)
for j, (ax, c) in enumerate(zip(axes, CANALES)):
    ax.plot(pasos, X_train[i, :, j], ".-", ms=3, label="entrada X (historia)")
    if j < N_TARGET:
        ax.plot(0, y_train[i, j], "r*", ms=12, label="salida y (a predecir)")
    ax.set_ylabel(c.replace("channel_", "ch"), rotation=0, labelpad=20)
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper left", fontsize=8)
axes[0].set_title(f"Muestra {i} de Train (t = {datos.index[t]}): "
                  f"{L} pasos x 7 canales -> 6 valores en t")
axes[-1].set_xlabel("pasos relativos a t (cada paso = 90 s)")
plt.tight_layout()
plt.savefig(os.path.join(DIR_SALIDA, "fig4_ejemplo_ventana.png"), dpi=120)
"""

# ---------------------------------------------------------------------------
# 7) GUARDADO
# ---------------------------------------------------------------------------
np.save(os.path.join(DIR_SALIDA, "matriz_escalada.npy"), matriz)
config = {"L": L, "canales": CANALES, "canales_target": CANALES_TARGET,
          "periodo_ciclo_pasos": periodo, "escalado": escalado}
with open(os.path.join(DIR_SALIDA, "config_ventanas.json"), "w") as f:
    json.dump(config, f, indent=2)
print(f"\nGuardado en {DIR_SALIDA}")

plt.show()
