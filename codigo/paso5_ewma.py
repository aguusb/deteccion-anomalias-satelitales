"""
TP Final - Etapa 5: Filtrado EWMA y deteccion por umbral adaptativo.

Que hace este script (programado a mano en NumPy):
  1. Carga las tablas de errores instantaneos de Val y Test (Etapa 4).
  2. Aplica el filtro recursivo EWMA: s_t = alpha * e_t + (1 - alpha) * s_{t-1}
     tanto al error medio como a cada uno de los 6 canales (41..46).
  3. Calcula sobre Val (regimen sano) los parametros estadisticos mu_0 y sigma_0
     y fija el umbral dinamico: Umbral = mu_0 + k * sigma_0.
  4. Genera la clasificacion binaria de alarma: C_hat_t = 1 si s_t > Umbral, 0 si no.
  5. Grafica el efecto del filtro EWMA ("antes vs. despues") sobre la anomalia id_96
     y sobre todo el periodo de Test.
  6. Guarda las tablas con errores suavizados y alarmas para las Etapas 6 y 7.

Salidas (TP Final/datos_procesados/ewma/):
  - ewma_val.pkl, ewma_test.pkl    DataFrames con e_t, s_t y alarma C_hat_t
  - config_ewma.json               alpha, k, mu_0, sigma_0 y umbrales calculados
  - fig9_ewma_antes_despues_id_96.png, fig10_ewma_panorama_test.png
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DIR_CODIGO = os.path.dirname(os.path.abspath(__file__))
DIR_TP = os.path.dirname(DIR_CODIGO)
DIR_DATOS = os.path.join(DIR_TP, "datos_procesados")
DIR_PRED = os.path.join(DIR_DATOS, "predicciones")
DIR_SALIDA = os.path.join(DIR_DATOS, "ewma")
os.makedirs(DIR_SALIDA, exist_ok=True)

NUM = [str(i) for i in range(41, 47)]     # canales target: "41" .. "46"

# Parametros del filtro EWMA y del umbral (Paso 4 de la Propuesta)
ALPHA = 0.05       # factor de suavizado en (0, 1): menor alpha = mas inercia/suavizado
K_UMBRAL = 3.0     # sensibilidad del umbral: Umbral = mu_0 + k * sigma_0 (k en [3, 4])



val = pd.read_pickle(os.path.join(DIR_PRED, "pred_val.pkl"))
test = pd.read_pickle(os.path.join(DIR_PRED, "pred_test.pkl"))
eventos = pd.read_csv(os.path.join(DIR_DATOS, "eventos_2004_2005.csv"),
                      index_col="ID", parse_dates=["StartTime", "EndTime"])

print(f"Cargados -> Val: {len(val):,} instantes | Test: {len(test):,} instantes")


# filtro ewma
def filtrar_ewma(e, alpha):
    """Media movil ponderada exponencialmente (EWMA):
         s_t = alpha * e_t + (1 - alpha) * s_{t-1}

    Otorga inercia a la secuencia de errores:
      - Un pico aislado de 1 solo paso se multiplica por alpha (ej. 0.05) y casi no mueve s_t.
      - Una anomalia real que se sostiene durante muchos pasos acumula peso y eleva s_t.
    """
    e = np.asarray(e, dtype=np.float64)
    s = np.empty_like(e)
    s[0] = e[0]                           # condicion inicial: primer error
    inercia = 1.0 - alpha
    for t in range(1, len(e)):
        s[t] = alpha * e[t] + inercia * s[t - 1]
    return s.astype(np.float32)



for tabla in [val, test]:
    # Suavizamos cada canal individual (util tambien para el SOM en la Etapa 7)
    for n in NUM:
        tabla[f"ewma_{n}"] = filtrar_ewma(tabla[f"err_{n}"].values, ALPHA)
    # Suavizamos el error medio del subsistema
    tabla["ewma_medio"] = filtrar_ewma(tabla["err_medio"].values, ALPHA)



# 3) UMBRAL DINAMICO DE DECISION: Umbral = mu0 + k * sigma0

# Calculamos media (mu0) y desviacion estandar (sigma0) de los errores
# residuales durante el regimen normal (Validacion).
mu0 = float(val["err_medio"].mean())
sigma0 = float(val["err_medio"].std())
umbral = mu0 + K_UMBRAL * sigma0

print("\n Umbral estadistico sobre regimen normal (Val) ")
print(f"  Media normal (mu_0)          = {mu0:.4f}")
print(f"  Desvio estandar (sigma_0)    = {sigma0:.4f}")
print(f"  Coeficiente k                = {K_UMBRAL:.1f}")
print(f"  Umbral = mu_0 + k * sigma_0  = {umbral:.4f}")

# Tambien guardamos el umbral individual de cada canal por si queremos
# diagnosticar que canal especifico disparo la alarma
umbrales_canal = {}
for n in NUM:
    m_c = float(val[f"err_{n}"].mean())
    s_c = float(val[f"err_{n}"].std())
    u_c = m_c + K_UMBRAL * s_c
    umbrales_canal[n] = {"mu0": m_c, "sigma0": s_c, "umbral": u_c}
    val[f"alarma_{n}"] = (val[f"ewma_{n}"] > u_c).astype(np.int8)
    test[f"alarma_{n}"] = (test[f"ewma_{n}"] > u_c).astype(np.int8)



# 4) CLASIFICACION BINARIA: C_hat_t = 1 (Anomalia) si s_t > Umbral, 0 (Normal)

val["alarma"] = (val["ewma_medio"] > umbral).astype(np.int8)
test["alarma"] = (test["ewma_medio"] > umbral).astype(np.int8)

# Comparamos cuantas falsas alarmas habria en Val y en Test sano SIN EWMA vs CON EWMA
fp_val_crudo = (val["err_medio"] > umbral).mean() * 100
fp_val_ewma = (val["alarma"] == 1).mean() * 100

sano_test = ~test["anomalia"]
fp_test_crudo = (test.loc[sano_test, "err_medio"] > umbral).sum()
fp_test_ewma = (test.loc[sano_test, "alarma"] == 1).sum()
pct_test_crudo = (test.loc[sano_test, "err_medio"] > umbral).mean() * 100
pct_test_ewma = (test.loc[sano_test, "alarma"] == 1).mean() * 100

print("\n Efecto del filtrado EWMA sobre los picos de ruido ")
print(f"  En Val (100% sano):   error crudo > Umbral = {fp_val_crudo:.2f}% | "
      f"con EWMA = {fp_val_ewma:.2f}% ({val['alarma'].sum()} instantes)")
print(f"  En Test (tramo sano): error crudo > Umbral = {pct_test_crudo:.2f}% ({fp_test_crudo:,} instantes) | "
      f"con EWMA = {pct_test_ewma:.2f}% ({fp_test_ewma:,} instantes)")



# 5) GRAFICOS DE VERIFICACION

COLOR_CAT = {"Anomaly": "red", "Rare Event": "orange"}


def sombrear(ax, desde=None, hasta=None):
    for _, ev in eventos.iterrows():
        if desde is not None and (ev["EndTime"] < desde or ev["StartTime"] > hasta):
            continue
        ax.axvspan(ev["StartTime"], ev["EndTime"],
                   color=COLOR_CAT.get(ev["Category"], "gray"), alpha=0.3, lw=0)


# --- Figura 9: "Antes vs. Despues" del EWMA en la anomalia sutil id_96
ev = eventos.loc["id_96"]
desde = ev["StartTime"] - pd.Timedelta("12h")
hasta = ev["EndTime"] + pd.Timedelta("12h")
tramo = test.loc[desde:hasta]

fig, axes = plt.subplots(3, 1, figsize=(14, 8.5), sharex=True,
                         gridspec_kw={"height_ratios": [2, 2, 1]})

# Panel 1: Error crudo e_t vs. Error suavizado s_t
axes[0].plot(tramo.index, tramo["err_medio"], lw=0.6, color="steelblue",
             alpha=0.55, label="Error crudo $e_t$ (con picos de ruido)")
axes[0].plot(tramo.index, tramo["ewma_medio"], lw=1.6, color="black",
             label=f"Error suavizado EWMA $s_t$ ($\\alpha={ALPHA}$)")
axes[0].axhline(umbral, color="green", ls="--", lw=1.4,
                label=f"Umbral $\\mu_0 + {K_UMBRAL:.0f}\\sigma_0 = {umbral:.3f}$")
sombrear(axes[0], desde, hasta)
axes[0].set_ylabel("Error medio")
axes[0].set_title("Efecto del filtro EWMA sobre la anomalia sutil id_96 (zona roja)")
axes[0].legend(loc="upper left")
axes[0].grid(alpha=0.3)

# Panel 2: Los 6 errores individuales suavizados con EWMA
for n in NUM:
    axes[1].plot(tramo.index, tramo[f"ewma_{n}"], lw=0.9, label=f"ewma ch{n}")
axes[1].axhline(umbral, color="green", ls="--", lw=1.2)
sombrear(axes[1], desde, hasta)
axes[1].set_ylabel("EWMA por canal")
axes[1].legend(loc="upper left", ncol=6, fontsize=8)
axes[1].grid(alpha=0.3)

# Panel 3: Clasificacion binaria C_hat_t (0 = Normal, 1 = Alarma)
axes[2].fill_between(tramo.index, 0, tramo["alarma"], step="post",
                     color="crimson", alpha=0.7, label="Alarma $\\hat{C}_t = 1$")
sombrear(axes[2], desde, hasta)
axes[2].set_yticks([0, 1])
axes[2].set_yticklabels(["0 (Normal)", "1 (Alarma)"])
axes[2].set_ylim(-0.1, 1.15)
axes[2].legend(loc="upper left")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(DIR_SALIDA, "fig9_ewma_antes_despues_id_96.png"), dpi=120)



# guardado
val.to_pickle(os.path.join(DIR_SALIDA, "ewma_val.pkl"))
test.to_pickle(os.path.join(DIR_SALIDA, "ewma_test.pkl"))

config_ewma = {
    "alpha": ALPHA,
    "k_umbral": K_UMBRAL,
    "mu0": mu0,
    "sigma0": sigma0,
    "umbral": umbral,
    "umbrales_canal": umbrales_canal,
}
with open(os.path.join(DIR_SALIDA, "config_ewma.json"), "w") as f:
    json.dump(config_ewma, f, indent=2)

print(f"\nGuardado en {DIR_SALIDA}")
plt.show()
