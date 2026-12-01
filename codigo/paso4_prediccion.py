"""
TP Final - Etapa 4: Prediccion sobre Test y calculo del error crudo.

Que hace este script:
  1. Carga la LSTM entrenada (Etapa 3) y los datos escalados (Etapa 2).
  2. Predice un paso adelante en Val y en Test (Test por partes, para no llenar la memoria).
  3. Calcula el residuo instantaneo por canal: e_t = |y_t - y_hat_t|.
  4. Mide cuanto error hay en regimen normal (Val) y cuanto dentro de cada evento etiquetado.
  5. Grafica el error a lo largo de todo el Test y zooms sobre eventos concretos.
  6. Guarda predicciones y errores para la etapa de deteccion (EWMA + umbral).

Salidas (TP Final/datos_procesados/predicciones/):
  - pred_val.pkl, pred_test.pkl   DataFrames indexados por fecha con real, prediccion y error
  - resumen_eventos.csv           error medio/maximo dentro de cada evento
  - fig7_error_test.png, fig8_zoom_<id>.png
"""

import os
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from ventanas import armar_ventanas
from modelo import cargar_modelo


DIR_CODIGO = os.path.dirname(os.path.abspath(__file__))
DIR_TP = os.path.dirname(DIR_CODIGO)
DIR_DATOS = os.path.join(DIR_TP, "datos_procesados")
DIR_VENT = os.path.join(DIR_DATOS, "ventanas")
DIR_SALIDA = os.path.join(DIR_DATOS, "predicciones")
os.makedirs(DIR_SALIDA, exist_ok=True)

TAM_PARTE = 4096                      # ventanas que se evaluan por lote en la GPU
EVENTOS_ZOOM = ["id_96", "id_10", "id_39"]   # sutil, caida brusca, rare event corto

dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Dispositivo:", dispositivo)


with open(os.path.join(DIR_VENT, "config_ventanas.json")) as f:
    cfg = json.load(f)
L = cfg["L"]
TARGET = cfg["canales_target"]
N_TARGET = len(TARGET)
NUM = [c.split("_")[1] for c in TARGET]          # "41", "42", ...

matriz = np.load(os.path.join(DIR_VENT, "matriz_escalada.npy"))
datos = pd.read_pickle(os.path.join(DIR_DATOS, "datos_alineados.pkl"))
eventos = pd.read_csv(os.path.join(DIR_DATOS, "eventos_2004_2005.csv"),
                      index_col="ID", parse_dates=["StartTime", "EndTime"])

modelo, ckpt = cargar_modelo(os.path.join(DIR_TP, "modelos", "modelo_lstm.pt"),
                             dispositivo)
print(f"Modelo cargado (mejor epoca {ckpt['mejor_epoca']}, MSE val {ckpt['mse_val']:.4f})")



matriz_t = torch.from_numpy(matriz).to(dispositivo) # sube la matriz a la gpu
vista_t = matriz_t.unfold(0, L, 1).permute(0, 2, 1)  # (N-L+1, L, 7) y la transforma
# creamos una vista deslizante con unfold() sin duplicar memoria. Asi armamos cada lote de
# 4096 ventanas directamente adentro de la placa de video en pocos segundos.

def predecir(indices):
    """Para cada instante t en 'indices' devuelve (real, prediccion), ambos (n, 6)."""
    idx_gpu = torch.from_numpy(indices - L).to(dispositivo) # 
    preds = []
    with torch.no_grad():                         # inferencia: no hacen falta gradientes ya que estamos prediciendo nomas, ahorra tiempo
        for i in range(0, len(idx_gpu), TAM_PARTE):
            xb = vista_t[idx_gpu[i:i + TAM_PARTE]]  # agarra un paquete de (4096, 80, 7) adentro de la GPU.
            y_hat = modelo(xb).cpu().numpy() # (4096, 6), los valores que predijo para el instante siguiente de cada ventana.
            preds.append(y_hat)
    real = matriz[indices, :N_TARGET] # valores reales de los sensores
    return real.astype(np.float32), np.concatenate(preds) # devuelve la matriz real de (N,6) y la de predicciones


def armar_tabla(indices, real, pred):
    """DataFrame indexado por la FECHA de cada instante t predicho.
    Asi, aunque hayamos salteado huecos, cada error queda en su hora real."""
    err = np.abs(real - pred)                     # residuo instantaneo por canal
    tabla = pd.DataFrame(index=datos.index[indices]) # creamos un dataframe con los indices de fecha
    for j, n in enumerate(NUM): # por cada sensor n
        tabla[f"real_{n}"] = real[:, j] # valor real del sensor 
        tabla[f"pred_{n}"] = pred[:, j] # valor predicho del sensor 
        tabla[f"err_{n}"] = err[:, j] # error absoluto del sensor 
    # Error combinado: promedio de los 6 canales (todos estan en la misma escala
    # porque cada uno fue estandarizado con su propio desvio)
    tabla["err_medio"] = err.mean(axis=1)
    # Etiquetas de la Etapa 1, alineadas al mismo instante
    cols_etiq = [f"etiq_{n}" for n in NUM] + ["anomalia"]
    tabla[cols_etiq] = datos[cols_etiq].values[indices]
    return tabla


print("\n=== 2) Prediccion ===")
tablas = {}
for nombre in ["val", "test"]:
    idx = np.load(os.path.join(DIR_VENT, f"idx_{nombre}.npy"))
    real, pred = predecir(idx)
    tablas[nombre] = armar_tabla(idx, real, pred)
    tablas[nombre].to_pickle(os.path.join(DIR_SALIDA, f"pred_{nombre}.pkl"))
    print(f"{nombre:>5}: {len(idx):,} predicciones | MSE = {np.mean((real - pred) ** 2):.4f}")

val, test = tablas["val"], tablas["test"]



# Val es comportamiento sano que la red no vio al entrenar: nos dice cuanto
# error "normal" tiene la red. Esa es la vara contra la que comparamos.
mu0 = val["err_medio"].mean()
sigma0 = val["err_medio"].std()
p99 = val["err_medio"].quantile(0.99)
print(f"\n=== 3) Error medio en Val (normal): mu0 = {mu0:.3f} | sigma0 = {sigma0:.3f} | "
      f"percentil 99 = {p99:.3f}")

normal_test = test.loc[~test["anomalia"], "err_medio"] # instantes en test que NO son anomalias, valor similar al de val
print(f"Test fuera de eventos: media = {normal_test.mean():.3f} | "
      f"{(normal_test > p99).mean() * 100:.1f}% de instantes superan el p99 de Val")

filas = []
for ev_id, ev in eventos.iterrows(): # itera sobre filas de eventos
    tramo = test.loc[ev["StartTime"]:ev["EndTime"], "err_medio"] # recorta los errores de predicción que cayeron exactamente entre la hora de inicio y la hora de fin de ese evento
    if len(tramo) == 0:          # id_93 cae en Train: no se evalua aca
        continue
    filas.append({
        "ID": ev_id, "Category": ev["Category"], "inicio": ev["StartTime"].date(),
        "horas": ev["duracion_h"], "instantes": len(tramo),
        "err_medio": tramo.mean(), "err_max": tramo.max(),
        "pct_sobre_p99": (tramo > p99).mean() * 100,     # % del evento por encima del p99
    })
resumen = pd.DataFrame(filas).set_index("ID")
resumen.to_csv(os.path.join(DIR_SALIDA, "resumen_eventos.csv"))
print("\nError dentro de cada evento del Test:")
print(resumen.round(2).to_string())



COLOR_CAT = {"Anomaly": "red", "Rare Event": "orange"}


def sombrear(ax, desde=None, hasta=None):
    for _, ev in eventos.iterrows():
        if desde is not None and (ev["EndTime"] < desde or ev["StartTime"] > hasta):
            continue
        ax.axvspan(ev["StartTime"], ev["EndTime"],
                   color=COLOR_CAT.get(ev["Category"], "gray"), alpha=0.3, lw=0)


# --- Figura 7: error a lo largo de todo el Test (maximo por hora, escala log)
por_hora = test["err_medio"].resample("1h").max()
fig, ax = plt.subplots(figsize=(15, 4.5))
ax.plot(por_hora.index, por_hora, lw=0.6, color="tab:blue", label="error medio (max por hora)")
ax.axhline(p99, color="green", ls="--", label=f"p99 de Val = {p99:.2f}")
sombrear(ax)
ax.set_yscale("log")
ax.set_ylabel("|y - y_hat| (escala log)")
ax.set_title("Error de prediccion en Test | rojo = Anomaly, naranja = Rare Event")
ax.legend(loc="upper left")
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(os.path.join(DIR_SALIDA, "fig7_error_test.png"), dpi=120)


# --- Figura 8: zoom sobre eventos (real vs prediccion de ch41 + error de los 6)
def zoom(ev_id, margen="12h"):
    ev = eventos.loc[ev_id]
    desde = ev["StartTime"] - pd.Timedelta(margen)
    hasta = ev["EndTime"] + pd.Timedelta(margen)
    tramo = test.loc[desde:hasta]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for ax, n in zip(axes[:2], ["41", "43"]):
        ax.plot(tramo.index, tramo[f"real_{n}"], lw=0.7, label="real")
        ax.plot(tramo.index, tramo[f"pred_{n}"], lw=0.7, label="LSTM")
        ax.set_ylabel(f"ch{n} (escalado)")
        sombrear(ax, desde, hasta)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper left")

    for n in NUM:
        axes[2].plot(tramo.index, tramo[f"err_{n}"], lw=0.5, alpha=0.6, label=f"ch{n}")
    axes[2].plot(tramo.index, tramo["err_medio"], lw=1.2, color="black", label="medio")
    axes[2].axhline(p99, color="green", ls="--", label="p99 Val")
    axes[2].set_ylabel("|y - y_hat|")
    sombrear(axes[2], desde, hasta)
    axes[2].legend(loc="upper left", ncol=8, fontsize=8)
    axes[2].grid(alpha=0.3)
    axes[0].set_title(f"Evento {ev_id} ({ev['Category']}, {ev['duracion_h']:.1f} h)")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_SALIDA, f"fig8_zoom_{ev_id}.png"), dpi=120)


for ev_id in EVENTOS_ZOOM:
    zoom(ev_id)

print(f"\nGuardado en {DIR_SALIDA}")
plt.show()
