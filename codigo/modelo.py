"""
Definicion de la red LSTM. La usan paso3 (entrenamiento) y paso4 (prediccion).
"""

import torch
import torch.nn as nn


class ModeloLSTM(nn.Module):
    """
    Entrada  x: (batch, L, 7)
      lstm1 -> recorre los L pasos y devuelve h en CADA paso: (batch, L, 64)
               (equivale a return_sequences=True de Keras)
      lstm2 -> recorre esa secuencia de L vectores; nos quedamos solo con el
               h del ULTIMO paso: (batch, 64)   (return_sequences=False)
      salida -> capa lineal 64 -> 6: una prediccion por canal target
    Salida y_hat: (batch, 6)
    """

    def __init__(self, n_entrada, n_ocultas, n_salida, dropout):
        super().__init__()
        # batch_first=True -> los tensores son (batch, tiempo, canales)
        self.lstm1 = nn.LSTM(n_entrada, n_ocultas, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(n_ocultas, n_ocultas, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.salida = nn.Linear(n_ocultas, n_salida)   # activacion lineal

    # h (dim=64) es el estado oculto (representacion del instante actual)
    # C (dim=64) es el estado de la celda (memoria a largo plazo)
    # C_t = f_t * C_{t-1} + i_t * C~
    # h_t = o_t * tanh(C_t)

    def forward(self, x):
        # nn.LSTM devuelve (secuencia_de_h, (h_final, C_final)).
        # Los estados h0 y C0 arrancan en cero en cada ventana (por defecto).
        sec1, _ = self.lstm1(x)          # (batch, L, 64)  h_1 ... h_L de la capa 1
        sec1 = self.drop1(sec1)
        sec2, _ = self.lstm2(sec1)       # (batch, L, 64)  h_1 ... h_L de la capa 2
        h_ultimo = sec2[:, -1, :]        # (batch, 64)     solo h_L
        h_ultimo = self.drop2(h_ultimo)
        return self.salida(h_ultimo)     # (batch, 6)


def cargar_modelo(ruta, dispositivo):
    """Reconstruye la red con los hiperparametros guardados y le carga los pesos."""
    ckpt = torch.load(ruta, map_location=dispositivo)
    hp = ckpt["hiperparametros"]
    modelo = ModeloLSTM(hp["n_entrada"], hp["n_ocultas"], hp["n_salida"], hp["dropout"])
    modelo.load_state_dict(ckpt["pesos"])
    modelo.to(dispositivo).eval()        # eval() -> Dropout apagado
    return modelo, ckpt
