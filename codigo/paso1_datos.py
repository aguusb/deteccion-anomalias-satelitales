"""
TP Final - Etapa 1: Exploracion, alineacion y recorte temporal.

Que hace este script:
  1. Lee los 7 canales (41..46 + 1) desde los .zip de la ESA y se queda con 2004-2005.
  2. Los lleva a una grilla de tiempo comun cada 90 segundos (una fila = un instante).
  3. Marca los huecos de datos que no se pueden rellenar con seguridad.
  4. Cruza la linea de tiempo con labels.csv para marcar los instantes anomalos.
  5. Define la particion cronologica Train / Val / Test.
  6. Grafica todo para verificar visualmente y guarda la tabla final en disco.

Salidas (carpeta TP Final/datos_procesados/):
  - datos_alineados.pkl  -> DataFrame (instantes x columnas) listo para la Etapa 2
  - eventos_2004_2005.csv -> lista de eventos que afectan a nuestros canales
  - fig1_panorama.png, fig2_zoom_evento.png
"""

import os
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 0) CONFIGURACION
# ---------------------------------------------------------------------------
# Rutas relativas a la ubicacion de este archivo, asi el script funciona
# sin importar desde que carpeta se lo ejecute.
DIR_CODIGO = os.path.dirname(os.path.abspath(__file__))
DIR_TP = os.path.dirname(DIR_CODIGO)
DIR_ESA = os.path.join(DIR_TP, "ESA-Mission1", "ESA-Mission1")
DIR_SALIDA = os.path.join(DIR_TP, "datos_procesados")
os.makedirs(DIR_SALIDA, exist_ok=True)

CANALES_TARGET = [f"channel_{i}" for i in range(41, 47)]  # los 6 que vamos a predecir
CANAL_CONTEXTO = "channel_1"                              # solo entra como "pista"
CANALES = CANALES_TARGET + [CANAL_CONTEXTO]               # 7 canales de entrada

FECHA_INICIO = "2004-01-01"
FECHA_FIN = "2006-01-01"   # excluyente: nos quedamos con 2004 y 2005 completos

PASO = "90s"               # resolucion de la grilla comun
MAX_RELLENO = 10           # cuantos pasos (10 x 90s = 15 min) se permite arrastrar
                           # el ultimo valor conocido para tapar un micro-hueco

# Particion cronologica (se justifica en la explicacion y se verifica en fig1)
FIN_TRAIN = "2004-06-15"   # Train: 2004-01-01 -> 2004-06-15
FIN_VAL = "2004-08-01"     # Val:   2004-06-15 -> 2004-08-01
                           # Test:  2004-08-01 -> 2005-12-31


# ---------------------------------------------------------------------------
# 1) LECTURA DE LOS CANALES
# ---------------------------------------------------------------------------
def leer_canal(nombre):
    """Lee el DataFrame de un canal y recorta al periodo 2004-2005.
    Si el canal ya fue descomprimido en channels/<nombre>/<nombre>, lo lee
    directo del disco (mas rapido); si no, lo abre desde el .zip."""
    ruta_extraida = os.path.join(DIR_ESA, "channels", nombre, nombre)
    ruta_zip = os.path.join(DIR_ESA, "channels", f"{nombre}.zip")

    if os.path.isfile(ruta_extraida):
        df = pd.read_pickle(ruta_extraida)
    else:
        with zipfile.ZipFile(ruta_zip) as z:
            df = pd.read_pickle(z.open(nombre))

    serie = df[nombre].loc[FECHA_INICIO:FECHA_FIN]
    serie = serie[serie.index < FECHA_FIN]
    return serie


def describir_muestreo(serie):
    """Diferencia de tiempo entre mediciones consecutivas (en segundos)."""
    dt = serie.index.to_series().diff().dt.total_seconds().dropna()
    return dt.median(), dt.max()


print("=== 1) Lectura de canales (2004-2005) ===")
series = {}
for c in CANALES:
    s = leer_canal(c)
    mediana_dt, max_dt = describir_muestreo(s)
    print(f"{c:>11}: {len(s):>9,} mediciones | paso tipico {mediana_dt:5.1f}s | "
          f"hueco maximo {max_dt/3600:6.2f} h | rango [{s.min():.3f}, {s.max():.3f}]")
    series[c] = s


# ---------------------------------------------------------------------------
# 2) ALINEACION EN UNA GRILLA COMUN DE 90 SEGUNDOS
# ---------------------------------------------------------------------------
# Problema: cada canal tiene sus propios timestamps (ch41..46 cada ~30 s,
# ch1 con rafagas de 3 s y tramos de 90 s). La LSTM necesita que la fila t
# tenga los 7 sensores medidos en el MISMO instante.
#
# Solucion: dividimos el tiempo en "cajones" de 90 s y en cada cajon nos
# quedamos con el PROMEDIO de las mediciones que cayeron adentro.
#   - Si en el cajon hubo 3 mediciones de ch41 -> promedio de las 3.
#   - Si no hubo ninguna -> NaN (dato faltante).
print("\n=== 2) Alineacion a grilla de", PASO, "===")
grilla = pd.date_range(FECHA_INICIO, FECHA_FIN, freq=PASO, inclusive="left") # Genera los rangos de tiempo de 90s

columnas = {}
for c in CANALES:
    columnas[c] = series[c].resample(PASO, origin=FECHA_INICIO).mean().reindex(grilla) # Promedio de los canales en cada cajon de 90s
datos = pd.DataFrame(columnas, index=grilla) # Une los canales en un dataframe con la grilla de tiempo
datos.index.name = "datetime" 
del series  # ya no las necesitamos

print(f"Grilla: {len(datos):,} instantes x {datos.shape[1]} canales")
print("Faltantes ANTES de rellenar (% de instantes):")
print((datos.isna().mean() * 100).round(2).to_string())


# ---------------------------------------------------------------------------
# 3) RELLENO DE MICRO-HUECOS Y MARCA DE HUECOS REALES
# ---------------------------------------------------------------------------
# Un cajon vacio aislado (90 s sin dato) es inofensivo: el sensor fisico no
# cambia tanto, asi que arrastramos el ultimo valor conocido (forward-fill).
# Pero NO inventamos datos en huecos largos (perdidas de enlace de horas):
# esos quedan marcados y en la Etapa 2 ninguna ventana podra atravesarlos.
datos = datos.ffill(limit=MAX_RELLENO) # rellena huecos con el ultimo valor conocido
datos["hueco"] = datos[CANALES].isna().any(axis=1) # marca con true donde sigue siendo NaN

print(f"\nTras ffill (max {MAX_RELLENO} pasos): {datos['hueco'].mean()*100:.2f}% "
      f"de instantes siguen con algun canal faltante -> marcados como 'hueco'")


# ---------------------------------------------------------------------------
# 4) CRUCE CON labels.csv (GROUND TRUTH)
# ---------------------------------------------------------------------------
# labels.csv: una fila por (evento, canal afectado) con StartTime y EndTime.
# anomaly_types.csv: categoria de cada evento (Anomaly / Rare Event / ...).
print("\n=== 4) Cruce con etiquetas ===")
labels = pd.read_csv(os.path.join(DIR_ESA, "labels.csv"),
                     parse_dates=["StartTime", "EndTime"])
tipos = pd.read_csv(os.path.join(DIR_ESA, "anomaly_types.csv"))
labels = labels.merge(tipos[["ID", "Category"]], on="ID", how="left")

# Las etiquetas vienen en UTC con zona horaria; el indice de los canales no
# tiene zona. Les sacamos la zona para poder compararlas.
labels["StartTime"] = labels["StartTime"].dt.tz_localize(None)
labels["EndTime"] = labels["EndTime"].dt.tz_localize(None)

# Solo eventos que tocan a nuestros 6 canales target y caen en 2004-2005
eventos = labels[labels["Channel"].isin(CANALES_TARGET)
                 & (labels["StartTime"] < FECHA_FIN)
                 & (labels["EndTime"] >= FECHA_INICIO)].copy()

# Una columna booleana por canal target: True si ese instante esta dentro
# de algun evento etiquetado para ESE canal. (Sirve en la evaluacion final
# para medir canal por canal.)
for c in CANALES_TARGET:
    col = "etiq_" + c.split("_")[1]          # etiq_41, etiq_42, ...
    datos[col] = False
    for _, ev in eventos[eventos["Channel"] == c].iterrows(): # Itera sobre los eventos
        # Redondeamos al cajon de 90 s que contiene el inicio/fin del evento
        ini = ev["StartTime"].floor(PASO) # Redondea al cajon de 90 segundos
        fin = ev["EndTime"].floor(PASO)
        datos.loc[ini:fin, col] = True

cols_etiq = [c for c in datos.columns if c.startswith("etiq_")] # Columnas que empiezan con etiq_
datos["anomalia"] = datos[cols_etiq].any(axis=1)  # crea una columna que sea True si algun canal esta afectado

resumen = (eventos.groupby("ID")
           .agg(StartTime=("StartTime", "min"), EndTime=("EndTime", "max"),
                Category=("Category", "first"),
                canales=("Channel", "nunique"),     # cuantos de los 6 canales afecta
                segmentos=("Channel", "count"))     # filas en labels.csv (un canal
                                                    # puede tener varios tramos)
           .sort_values("StartTime"))
resumen["duracion_h"] = ((resumen["EndTime"] - resumen["StartTime"])
                         .dt.total_seconds() / 3600).round(2)
print(f"{len(resumen)} eventos afectan a los canales 41-46 en 2004-2005:")
print(resumen.to_string())
print(f"Instantes etiquetados: {datos['anomalia'].sum():,} "
      f"({datos['anomalia'].mean()*100:.2f}% del total)")
resumen.to_csv(os.path.join(DIR_SALIDA, "eventos_2004_2005.csv"))


# ---------------------------------------------------------------------------
# 5) PARTICION CRONOLOGICA
# ---------------------------------------------------------------------------
# Nada de mezclar al azar: el pasado entrena, el futuro evalua.
datos["conjunto"] = "test"
datos.loc[datos.index < FIN_VAL, "conjunto"] = "val"
datos.loc[datos.index < FIN_TRAIN, "conjunto"] = "train"

print("\n=== 5) Particion ===")
for nombre in ["train", "val", "test"]:
    parte = datos[datos["conjunto"] == nombre]
    print(f"{nombre:>5}: {parte.index[0].date()} -> {parte.index[-1].date()} | "
          f"{len(parte):>7,} instantes | anomalos: {parte['anomalia'].sum():>5,} | "
          f"huecos: {parte['hueco'].sum():>6,}")


# ---------------------------------------------------------------------------
# 6) GRAFICOS DE VERIFICACION
# ---------------------------------------------------------------------------
COLOR_CAT = {"Anomaly": "red", "Rare Event": "orange"}


def sombrear_eventos(ax, desde=None, hasta=None):
    for _, ev in resumen.iterrows():
        if desde is not None and (ev["EndTime"] < desde or ev["StartTime"] > hasta):
            continue
        ax.axvspan(ev["StartTime"], ev["EndTime"],
                   color=COLOR_CAT.get(ev["Category"], "gray"), alpha=0.35, lw=0)


# --- Figura 1: panorama de los 2 anios (promedio por hora para que sea liviano)
horario = datos[CANALES].resample("1h").mean()
fig, axes = plt.subplots(len(CANALES), 1, figsize=(15, 13), sharex=True)
for ax, c in zip(axes, CANALES):
    ax.plot(horario.index, horario[c], lw=0.5, color="tab:blue")
    sombrear_eventos(ax)
    ax.axvline(pd.Timestamp(FIN_TRAIN), color="green", ls="--", lw=1.2)
    ax.axvline(pd.Timestamp(FIN_VAL), color="purple", ls="--", lw=1.2)
    ax.set_ylabel(c.replace("channel_", "ch"), rotation=0, labelpad=20)
    ax.grid(alpha=0.3)
axes[0].set_title("Canales 41-46 + 1 (prom. horario) | rojo=Anomaly, naranja=Rare Event | "
                  "verde=fin Train, violeta=fin Val")
plt.tight_layout()
plt.savefig(os.path.join(DIR_SALIDA, "fig1_panorama.png"), dpi=120)

# --- Figura 2: zoom a resolucion real (90 s) sobre una anomalia del test
ev = resumen.loc["id_96"]
desde = ev["StartTime"] - pd.Timedelta("2D")
hasta = ev["EndTime"] + pd.Timedelta("2D")
tramo = datos.loc[desde:hasta]
fig, axes = plt.subplots(len(CANALES), 1, figsize=(15, 12), sharex=True)
for ax, c in zip(axes, CANALES):
    ax.plot(tramo.index, tramo[c], lw=0.6, color="tab:blue")
    sombrear_eventos(ax, desde, hasta)
    ax.set_ylabel(c.replace("channel_", "ch"), rotation=0, labelpad=20)
    ax.grid(alpha=0.3)
axes[0].set_title(f"Zoom evento id_96 ({ev['Category']}) a resolucion de 90 s")
plt.tight_layout()
plt.savefig(os.path.join(DIR_SALIDA, "fig2_zoom_evento.png"), dpi=120)


# ---------------------------------------------------------------------------
# 7) GUARDADO
# ---------------------------------------------------------------------------
ruta_pkl = os.path.join(DIR_SALIDA, "datos_alineados.pkl")
datos.to_pickle(ruta_pkl)  # pickle guarda el DataFrame completo (instantes x canales)
print(f"\nGuardado: {ruta_pkl}")
print("Columnas:", list(datos.columns))

datos = pd.read_pickle(
    os.path.join(DIR_SALIDA, "datos_alineados.pkl")
)
print(datos.head())

plt.show()
