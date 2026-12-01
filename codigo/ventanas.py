"""
Funciones compartidas para armar ventanas deslizantes.
Las usan paso2_ventanas.py, paso3 (entrenamiento) y paso4 (prediccion).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def indices_validos(malo, L):
    """Devuelve los instantes t cuyas ventanas son validas.

    Un instante t es valido si las L+1 filas [t-L, ..., t-1, t] (la historia
    de entrada mas el propio t) son todas "buenas", es decir malo == False.

    malo: array booleano de largo N (True = hueco o anomalia a evitar).

    Truco para no hacer un for de 700.000 vueltas: suma acumulada.
    cuenta[t] = cantidad de filas malas entre t-L y t (inclusive). Si es 0,
    la ventana esta limpia.
    """
    # Convertimos True/False en 1/0
    malo = np.asarray(malo, dtype=np.int64)

    # Cantidad acumulada de malos
    acum = np.concatenate([[0], np.cumsum(malo)])

    # Posibles instantes de predicción
    t = np.arange(L, len(malo))

    # Cantidad de malos en cada ventana [t-L, t]
    cuenta = acum[t + 1] - acum[t - L]

    # Devolvemos solo los instantes cuyas ventanas no tienen malos
    return t[cuenta == 0] # Devuelve los indices t donde la ventana es valida



def armar_ventanas(matriz, indices_t, L, n_target):
    """Construye los pares (X, y) para los instantes t indicados.

    matriz:    (N, n_canales) datos ya escalados, una fila por instante.
    indices_t: instantes a predecir (salida de indices_validos).
    L:         largo de la historia.
    n_target:  cuantas de las primeras columnas son las que se predicen.

    Devuelve:
      X: (n_muestras, L, n_canales) -> filas t-L ... t-1 (todas las columnas)
      y: (n_muestras, n_target)     -> fila t, solo las columnas target

    sliding_window_view arma TODAS las ventanas de largo L sin copiar memoria
    (es una "vista" sobre la matriz original). vista[s] = filas s..s+L-1.
    Para predecir t necesitamos la ventana que empieza en s = t - L.
    """
    vista = sliding_window_view(matriz, window_shape=L, axis=0)  # (N-L+1 ventanas, canales, L)
    X = vista[indices_t - L]                  # aca recien se copian los datos
    X = np.transpose(X, (0, 2, 1))            # -> (muestras, L, canales)
    y = matriz[indices_t, :n_target]          # y son los valores a predecir, es decir, el target
    return np.ascontiguousarray(X, dtype=np.float32), y.astype(np.float32)
# float 32 ya que reduce el uso de memoria
# el np.ascontiguousarray lo utilizamos ya que np.transpose puede desorganizar el orden de los datos