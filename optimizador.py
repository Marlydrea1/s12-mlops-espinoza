"""
DATASA · Optimizador del orden de descarga (Grupo 5 · TASA).

Lo usan app.py (producción) y el notebook de Colab (backtest): un solo código, las mismas cifras.
Solo numpy, pandas y la librería estándar (restricción de la guía de despliegue).

Idea:
- El modelo de MLflow es el EVALUADOR: estima el TVN a la descarga de cada embarcación según la
  espera (`Esp` = horas entre su arribo y el inicio de su descarga).
- Antes de buscar, se calcula para cada embarcación su curva TVN(espera) en una malla de esperas,
  con una sola llamada al modelo. La búsqueda lee esas curvas, sin volver a llamar al modelo.
- La simulación asigna las embarcaciones, en el orden dado, a la primera línea libre. La espera de
  cada una es acumulada: desde su arribo hasta que empieza su descarga, incluido lo que ya esperó.
- Objetivo, en orden de prioridad: (1) horas por encima de la espera máxima (solo si se configura;
  entonces el tope manda sobre las TM), (2) TM que terminan sobre el umbral, (3) TVN ponderado por TM.
- Candidatos: FIFO, voraz y búsqueda local desde cada uno. Gana el de mejor objetivo; ante un
  empate se queda el primero (FIFO), así el orden recomendado nunca es peor que FIFO.
"""
import time

import numpy as np
import pandas as pd

MALLA_ESPERA = np.arange(0.0, 48.0 + 1e-9, 0.25)  # horas: 0 a 48 h cada 15 min


def malla_para(llegada, duracion, paso: float = 0.25) -> np.ndarray:
    """Malla que cubre la mayor espera posible de la cola (mínimo 48 h): nada queda fuera de las curvas."""
    llegada = np.asarray(llegada, dtype=float)
    horizonte = float(np.sum(duracion)) + max(0.0, float(llegada.max())) - min(0.0, float(llegada.min()))
    return np.arange(0.0, max(48.0, np.ceil(horizonte)) + 1e-9, paso)


# --------------------------------------------------------------------------------------
# Curvas TVN(espera)
# --------------------------------------------------------------------------------------
def construir_curvas(predecir, filas: pd.DataFrame, col_espera: str = "Esp",
                     malla: np.ndarray = MALLA_ESPERA) -> np.ndarray:
    """
    Una fila por embarcación (columnas del modelo) → matriz n × len(malla) con el TVN estimado
    para cada espera de la malla. `predecir(df)` es la predicción del modelo.
    """
    base = filas.reset_index(drop=True)
    n, m = len(base), len(malla)
    grande = base.iloc[np.repeat(np.arange(n), m)].reset_index(drop=True)
    grande[col_espera] = np.tile(np.asarray(malla, dtype=float), n)
    return np.asarray(predecir(grande), dtype=float).reshape(n, m)


def leer_curvas(curvas: np.ndarray, espera: np.ndarray, malla: np.ndarray = MALLA_ESPERA) -> np.ndarray:
    """TVN de cada embarcación para su espera, por interpolación lineal (fuera de la malla: el borde)."""
    paso = float(malla[1] - malla[0])
    x = np.clip(np.asarray(espera, dtype=float), malla[0], malla[-1])
    k = np.minimum(((x - malla[0]) / paso).astype(int), len(malla) - 2)
    w = (x - malla[k]) / paso
    filas = np.arange(len(x))
    return curvas[filas, k] * (1.0 - w) + curvas[filas, k + 1] * w


# --------------------------------------------------------------------------------------
# Simulación y objetivo
# --------------------------------------------------------------------------------------
def simular(orden, llegada, duracion, n_lineas: int, disponible: float = 0.0):
    """
    Asigna cada embarcación, en el orden dado, a la línea que se libera primero.
    `llegada` puede ser negativa (ya esperaba al momento de decidir); las líneas quedan libres
    desde `disponible`. Devuelve inicio, fin y línea (índice 0) por embarcación.
    """
    n = len(llegada)
    libres = [float(disponible)] * int(n_lineas)
    inicio, fin = np.empty(n), np.empty(n)
    linea = np.empty(n, dtype=int)
    for i in orden:
        lin = min(range(len(libres)), key=libres.__getitem__)
        empieza = max(float(llegada[i]), libres[lin])
        inicio[i], fin[i], linea[i] = empieza, empieza + float(duracion[i]), lin
        libres[lin] = fin[i]
    return inicio, fin, linea


def objetivo(tvn, toneladas, espera, umbral: float, espera_maxima=None) -> tuple:
    """Tupla comparable (menor es mejor): exceso de espera, TM sobre el umbral, TVN ponderado por TM."""
    tvn, ton, esp = (np.asarray(v, dtype=float) for v in (tvn, toneladas, espera))
    exceso = 0.0 if espera_maxima is None else float(np.clip(esp - float(espera_maxima), 0.0, None).sum())
    tm_sobre = float(ton[tvn > umbral].sum())
    tvn_pond = float((tvn * ton).sum() / ton.sum())
    return (round(exceso, 6), round(tm_sobre, 6), round(tvn_pond, 6))


def mejor_candidato(objetivos: dict) -> str:
    """Nombre del candidato con menor objetivo; en empate gana el primero del diccionario (FIFO)."""
    nombres = list(objetivos)
    mejor = nombres[0]
    for nombre in nombres[1:]:
        if objetivos[nombre] < objetivos[mejor]:
            mejor = nombre
    return mejor


# --------------------------------------------------------------------------------------
# Órdenes candidatos
# --------------------------------------------------------------------------------------
def orden_fifo(llegada) -> list:
    return [int(i) for i in np.argsort(np.asarray(llegada, dtype=float), kind="stable")]


def orden_voraz(llegada, duracion, toneladas, curvas, n_lineas: int, umbral: float,
                malla: np.ndarray = MALLA_ESPERA, disponible: float = 0.0) -> list:
    """
    Cada vez que se libera una línea elige, entre las que ya arribaron:
      1) las 'salvables' (≤ umbral si descargan ahora, > umbral si esperan un turno), la de mayor riesgo;
      2) si no hay, la que más TVN × TM perdería por esperar un turno.
    """
    llegada = np.asarray(llegada, dtype=float)
    pendientes = set(range(len(llegada)))
    libres = [float(disponible)] * int(n_lineas)
    orden = []
    while pendientes:
        lin = min(range(len(libres)), key=libres.__getitem__)
        t = libres[lin]
        listos = sorted(i for i in pendientes if llegada[i] <= t)
        if not listos:
            t = float(min(llegada[i] for i in pendientes))
            listos = sorted(i for i in pendientes if llegada[i] <= t)
        turno = float(np.mean([duracion[i] for i in pendientes]))
        esp_ahora = np.array([t - llegada[i] for i in listos])
        ahora = leer_curvas(curvas[listos], esp_ahora, malla)
        luego = leer_curvas(curvas[listos], esp_ahora + turno, malla)

        def clave(j):
            salvable = ahora[j] <= umbral < luego[j]
            riesgo = luego[j] if salvable else (luego[j] - ahora[j]) * toneladas[listos[j]]
            return (0 if salvable else 1, -riesgo, llegada[listos[j]])

        elegido = listos[min(range(len(listos)), key=clave)]
        orden.append(elegido)
        pendientes.remove(elegido)
        libres[lin] = max(t, llegada[elegido]) + float(duracion[elegido])
    return orden


def busqueda_local(orden, evaluar, limite_s: float = 1.0) -> list:
    """
    Mejora un orden moviendo una embarcación a otra posición (inserción) o intercambiando dos.
    Acepta cada movimiento que baja el objetivo y repite hasta que no mejora o se acaba el tiempo.
    """
    mejor = list(orden)
    f_mejor = evaluar(mejor)
    n = len(mejor)
    t0 = time.perf_counter()
    mejoro = True
    while mejoro and time.perf_counter() - t0 < limite_s:
        mejoro = False
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                # inserción: mover la posición a a la posición b
                cand = mejor[:a] + mejor[a + 1:]
                cand.insert(b, mejor[a])
                f = evaluar(cand)
                if f < f_mejor:
                    mejor, f_mejor, mejoro = cand, f, True
                    continue
                # intercambio de las posiciones a y b (cada par una vez)
                if a < b:
                    cand = list(mejor)
                    cand[a], cand[b] = cand[b], cand[a]
                    f = evaluar(cand)
                    if f < f_mejor:
                        mejor, f_mejor, mejoro = cand, f, True
            if time.perf_counter() - t0 >= limite_s:
                break
    return mejor


def optimizar(llegada, duracion, toneladas, curvas, n_lineas: int, umbral: float,
              malla: np.ndarray = MALLA_ESPERA, disponible: float = 0.0, espera_maxima=None,
              limite_s: float = 2.0) -> dict:
    """
    Devuelve {nombre: orden} con los candidatos en este orden: FIFO, Voraz, Búsqueda local (FIFO),
    Búsqueda local (Voraz). Quien llama los evalúa con el modelo y elige con `mejor_candidato`.
    Las curvas se vuelven no decrecientes (esperar más no puede bajar el TVN) para que la búsqueda
    no aproveche irregularidades del modelo.
    """
    llegada = np.asarray(llegada, dtype=float)
    duracion = np.asarray(duracion, dtype=float)
    toneladas = np.asarray(toneladas, dtype=float)
    curvas = np.maximum.accumulate(np.asarray(curvas, dtype=float), axis=1)

    def evaluar(orden):
        inicio, _, _ = simular(orden, llegada, duracion, n_lineas, disponible)
        espera = inicio - llegada
        return objetivo(leer_curvas(curvas, espera, malla), toneladas, espera, umbral, espera_maxima)

    candidatos = {
        "FIFO": orden_fifo(llegada),
        "Voraz": orden_voraz(llegada, duracion, toneladas, curvas, n_lineas, umbral, malla, disponible),
    }
    for nombre in ("FIFO", "Voraz"):
        candidatos[f"Búsqueda local ({nombre})"] = busqueda_local(candidatos[nombre], evaluar, limite_s / 2)
    return candidatos
