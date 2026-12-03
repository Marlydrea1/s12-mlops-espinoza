"""
DATASA · Estimación de TVN a la descarga y priorización de la cola (Grupo 5 · TASA).

Usuario: el jefe de turno de planta, que decide en tiempo real el orden de descarga.

Principios (Guía de despliegue §6.2):
- Las cifras las pone el modelo exportado en modelo/ (mlflow.pyfunc); no hay fórmulas de respaldo.
- Las variables, rangos, categorías, umbral e intervalo se leen de config_app.json:
  si se reentrena, se reemplazan modelo/ y config_app.json y este archivo no cambia.
- La espera se simula con la variable del modelo `Esp` (horas entre arribo e inicio de descarga).
- El orden de descarga lo busca optimizador.py (el mismo que usa el backtest del notebook).
- Cada consulta queda en inferencias.csv con todas sus variables de entrada (base del monitoreo).
"""
import csv
import html
import json
import os
import threading
from datetime import datetime

import gradio as gr
import numpy as np
import pandas as pd

import optimizador as opt

RUTA_CONFIG = "config_app.json"
RUTA_LOG = "inferencias.csv"

# Columnas con un papel especial en la simulación de la cola (nombres exactos de la data).
COL_ESPERA = "Esp"              # horas entre arribo e inicio de descarga
COL_HORA = "hora_arrib_h"       # hora de arribo (0-24)
COL_FRIO = "Frio"               # código de frío; solo "RC" = con frío
COL_ES_FRIO = "es_con_frio"     # derivada de Frio (si el modelo aún la usa)
COL_DIA = "dia_sem_arrib"       # día de la semana (0=Lun..6=Dom)
COL_PLANTA = "PLANTA"           # en la cola se elige una sola vez (una cola = una planta)
COL_TM = "TM"                   # tonelaje descargado (posterior al arribo): en la cola se iguala a Decl
COLS_FUGA = {"Tvn/Tdc A"}       # contiene el objetivo; en la cola se envía vacía (la imputa el modelo)


# --------------------------------------------------------------------------------------
# 1. Configuración
# --------------------------------------------------------------------------------------
def cargar_config() -> dict:
    if not os.path.exists(RUTA_CONFIG):
        raise SystemExit(f"No se encontró {RUTA_CONFIG}: súbalo a la raíz del repositorio junto a modelo/.")
    with open(RUTA_CONFIG, encoding="utf-8") as f:
        return json.load(f)


CFG = cargar_config()
CAMPOS = CFG["campos"]
COLUMNAS = [c["columna"] for c in CAMPOS]
POR_COLUMNA = {c["columna"]: c for c in CAMPOS}

TITULO = CFG.get("titulo_app", "DATASA — Estimación de TVN y priorización de descarga")
UMBRAL = float(CFG.get("umbral_tvn_mg", 30.0))
MARGEN_ATENCION = float(CFG.get("margen_atencion_mg", 4.0))
VEL_TPH = float(CFG.get("velocidad_descarga_tph_por_ep", 120.0))
MAX_LINEAS = int(CFG.get("max_eps_paralelo", 3))
MAX_COLA = int(CFG.get("max_eps_cola", 20))
DIF_USD_TM = float(CFG.get("diferencial_super_prime_usd_tm", 100.0))
TASA_GUIA_MG_H = float(CFG.get("tasa_deterioro_mg_h", 0.68))  # solo si el modelo no usa Esp
COL_TON = "Decl" if "Decl" in COLUMNAS else ("TM" if "TM" in COLUMNAS else "Decl")
LINEAS_DEF = max(1, min(MAX_LINEAS, int(CFG.get("lineas_por_defecto", MAX_LINEAS))))
PLANTA_DEF = CFG.get("planta_por_defecto", "Chimbote")
ESPERA_MAX = CFG.get("espera_maxima_h")  # None = sin tope de espera por embarcación
LIMITE_OPT_S = float(CFG.get("limite_optimizacion_s", 2.0))


def leer_residuos() -> tuple[float, float, str]:
    """Intervalo del 80 %: residuos del test generados por el notebook (Parte 3)."""
    for fuente in (CFG.get("regresion") or {}, CFG):
        if "residuo_inferior" in fuente and "residuo_superior" in fuente:
            return float(fuente["residuo_inferior"]), float(fuente["residuo_superior"]), "residuos del test"
    margen = float(CFG.get("intervalo_80_margen_abs", 0.0))
    return -margen, margen, "margen simétrico provisional (regenerar config_app.json)"


RES_INF, RES_SUP, ORIGEN_IC = leer_residuos()


def es_categoria(col: str) -> bool:
    """Manda la firma del modelo; config_app.json solo si la columna no está en la firma."""
    if col in TIPOS_FIRMA:
        return TIPOS_FIRMA[col]
    return POR_COLUMNA.get(col, {}).get("tipo") == "categoria"


def opciones(col: str) -> list:
    return list(POR_COLUMNA.get(col, {}).get("opciones", []))


# --------------------------------------------------------------------------------------
# 2. Modelo (sin respaldo: si falla, se informa y no se inventan cifras)
# --------------------------------------------------------------------------------------
def cargar_modelo():
    try:
        import mlflow

        modelo = mlflow.pyfunc.load_model("modelo")
        return modelo, None
    except Exception as e:  # se muestra en la app; no se reemplaza por otra fórmula
        return None, f"{type(e).__name__}: {e}"


MODELO, ERROR_MODELO = cargar_modelo()


def leer_firma() -> tuple[list, dict, set]:
    """Columnas, tipos y columnas obligatorias de la firma de MLflow (sin firma: las de config)."""
    if MODELO is not None:
        esquema = MODELO.metadata.get_input_schema()
        if esquema is not None:
            nombres = esquema.input_names()
            tipos = {spec.name: "string" in str(spec.type).lower() for spec in esquema.inputs}
            obligatorias = {spec.name for spec in esquema.inputs if getattr(spec, "required", True)}
            return nombres, tipos, obligatorias
    return COLUMNAS, {c: POR_COLUMNA[c].get("tipo") == "categoria" for c in COLUMNAS}, set(COLUMNAS)


COLS_FIRMA, TIPOS_FIRMA, OBLIGATORIAS = leer_firma()


def leer_uuid_modelo() -> str:
    try:
        with open(os.path.join("modelo", "MLmodel"), encoding="utf-8") as f:
            for linea in f:
                if linea.startswith("model_uuid:"):
                    return linea.split(":", 1)[1].strip()
    except OSError:
        pass
    return "desconocido"


UUID_MODELO = leer_uuid_modelo()


def a_float(valor) -> float:
    if valor is None:
        return np.nan
    if isinstance(valor, str):
        valor = valor.strip().replace(",", ".")
        if valor == "":
            return np.nan
    try:
        return float(valor)
    except (TypeError, ValueError):
        raise ValueError(f"valor no numérico: {valor!r}")


def a_categoria(col: str, valor) -> str:
    texto = "" if valor is None or (isinstance(valor, float) and np.isnan(valor)) else str(valor).strip()
    if texto == "" and "SIN_DATO" in opciones(col):
        return "SIN_DATO"
    return texto


def es_con_frio(valor_frio) -> float:
    return 1.0 if a_categoria(COL_FRIO, valor_frio).upper() == "RC" else 0.0


def armar_df(filas: list[dict]) -> pd.DataFrame:
    """
    DataFrame con las columnas exactas de la firma: numéricas float, categóricas str.
    es_con_frio siempre se deriva de Frio (regla de negocio: solo RC = 1).
    Lanza ValueError si falta un valor obligatorio de la firma.
    """
    registros = []
    for n, fila in enumerate(filas, start=1):
        reg = {}
        for col in COLS_FIRMA:
            if col == COL_ES_FRIO and COL_FRIO in fila:
                valor = es_con_frio(fila[COL_FRIO])
            else:
                valor = fila.get(col)
            reg[col] = a_categoria(col, valor) if es_categoria(col) else a_float(valor)
            vacio = reg[col] == "" if es_categoria(col) else np.isnan(reg[col])
            if vacio and col in OBLIGATORIAS:
                etiqueta = POR_COLUMNA.get(col, {}).get("etiqueta", col)
                raise ValueError(f"falta '{etiqueta}'" + (f" en la fila {n}" if len(filas) > 1 else ""))
        registros.append(reg)
    return pd.DataFrame(registros, columns=COLS_FIRMA)


def predecir_df(df: pd.DataFrame) -> np.ndarray:
    if MODELO is None:
        raise gr.Error(f"El modelo no está disponible, no se puede estimar. Causa: {ERROR_MODELO}")
    try:
        return np.asarray(MODELO.predict(df), dtype=float).ravel()
    except Exception as e:
        raise gr.Error(f"El modelo no pudo procesar la consulta: {e}")


def intervalo(estimado: float) -> tuple[float, float]:
    """Residuos = cuantiles 10 % y 90 % de (real − estimado) en el test: se suman al estimado."""
    return max(0.0, estimado + RES_INF), estimado + RES_SUP


def decidir(estimado: float, superior: float) -> tuple[str, str]:
    if estimado > UMBRAL:
        return "URGENTE", f"Descargar de inmediato: el TVN estimado supera {UMBRAL:.0f} mg N/100 g."
    if estimado > UMBRAL - MARGEN_ATENCION or superior > UMBRAL:
        return "ATENCIÓN", f"Asignar línea pronto: el intervalo alcanza el umbral de {UMBRAL:.0f} mg N/100 g."
    return "NORMAL", "Prioridad normal: dentro del margen seguro."


COLORES = {"NORMAL": ("#15803d", "#dcfce7"), "ATENCIÓN": ("#b45309", "#fef3c7"), "URGENTE": ("#b91c1c", "#fee2e2")}


def avisos_rango(fila: dict) -> list[str]:
    """Valores fuera del rango visto en entrenamiento: la estimación es menos confiable."""
    avisos = []
    for col, valor in fila.items():
        campo = POR_COLUMNA.get(col)
        if not campo or campo.get("tipo") == "categoria":
            continue
        x = a_float(valor)
        if np.isnan(x):
            continue
        if ("min" in campo and x < campo["min"]) or ("max" in campo and x > campo["max"]):
            avisos.append(f"{campo.get('etiqueta', col)} = {x:g} (entrenamiento: {campo['min']:g}–{campo['max']:g})")
    return avisos


# --------------------------------------------------------------------------------------
# 3. Registro de inferencias (una columna por variable de entrada)
# --------------------------------------------------------------------------------------
COLS_LOG = (["timestamp", "modo", "modelo_uuid", "ep"]
            + list(dict.fromkeys(COLS_FIRMA + COLUMNAS))
            + ["tvn_estimado_mg", "ic80_inf", "ic80_sup", "umbral_mg", "decision"])
CANDADO_LOG = threading.Lock()


def registro_de(entrada: dict, modo: str, ep: str, estimado: float, inferior: float, superior: float,
                decision: str) -> dict:
    """Fila del log con los valores que entraron al modelo (ya normalizados)."""
    return {**entrada, "modo": modo, "ep": ep, "tvn_estimado_mg": round(estimado, 4),
            "ic80_inf": round(inferior, 4), "ic80_sup": round(superior, 4), "decision": decision}


def registrar(registros: list[dict]) -> None:
    with CANDADO_LOG:
        _registrar(registros)


def _registrar(registros: list[dict]) -> None:
    try:
        nuevo = not os.path.exists(RUTA_LOG)
        if not nuevo:
            with open(RUTA_LOG, encoding="utf-8", newline="") as f:
                cabecera = next(csv.reader(f), [])
            if cabecera != COLS_LOG:  # registro de una versión anterior: se archiva, no se mezcla
                os.replace(RUTA_LOG, f"inferencias_anterior_{datetime.now():%Y%m%d_%H%M%S}.csv")
                nuevo = True
        with open(RUTA_LOG, "a", encoding="utf-8", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=COLS_LOG, extrasaction="ignore")
            if nuevo:
                escritor.writeheader()
            ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for reg in registros:
                escritor.writerow({"timestamp": ahora, "modelo_uuid": UUID_MODELO, "umbral_mg": UMBRAL, **reg})
    except OSError as e:
        gr.Warning(f"La consulta no se pudo registrar en {RUTA_LOG}: {e}")


def obtener_log() -> str:
    if not os.path.exists(RUTA_LOG):
        with open(RUTA_LOG, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(COLS_LOG)
    return RUTA_LOG


# --------------------------------------------------------------------------------------
# 4. Predicción individual — endpoint /predecir (entradas en el orden de config_app.json)
# --------------------------------------------------------------------------------------
def tarjeta_html(estimado: float, inferior: float, superior: float, decision: str, texto: str,
                 avisos: list[str]) -> str:
    color, fondo = COLORES[decision]
    bloque_avisos = ""
    if avisos:
        items = "".join(f"<li>{html.escape(a)}</li>" for a in avisos)
        bloque_avisos = (f'<div style="margin-top:10px;font-size:.85rem;color:#92400e;">'
                         f'Fuera del rango de entrenamiento (estimación menos confiable):<ul>{items}</ul></div>')
    return (
        f'<div style="border:1px solid #e2e8f0;border-radius:12px;padding:16px;background:#fff;">'
        f'<div style="font-size:.85rem;color:#64748b;">TVN estimado a la descarga</div>'
        f'<div style="font-size:2.2rem;font-weight:800;color:#0f172a;">{estimado:.1f} '
        f'<span style="font-size:1rem;font-weight:500;">mg N/100 g</span></div>'
        f'<div style="font-size:.85rem;color:#475569;">Intervalo 80 %: {inferior:.1f} – {superior:.1f} '
        f'· Umbral: {UMBRAL:.0f}</div>'
        f'<div style="margin-top:12px;padding:10px 12px;border-radius:8px;background:{fondo};color:{color};'
        f'font-weight:700;">{decision} — {html.escape(texto)}</div>{bloque_avisos}</div>'
    )


def predecir(*valores):
    # Las categóricas llegan validadas por gr.Dropdown (rechaza valores fuera de choices, también por API).
    fila = dict(zip(COLUMNAS, valores))
    try:
        df = armar_df([fila])
    except ValueError as e:
        raise gr.Error(f"Revise los datos ingresados: {e}")
    estimado = float(predecir_df(df)[0])
    inferior, superior = intervalo(estimado)
    decision, texto = decidir(estimado, superior)
    registrar([registro_de(df.iloc[0].to_dict(), "individual", "", estimado, inferior, superior, decision)])
    return (estimado, f"{inferior:.1f} – {superior:.1f} mg N/100 g", decision,
            tarjeta_html(estimado, inferior, superior, decision, texto, avisos_rango(fila)), RUTA_LOG)


# --------------------------------------------------------------------------------------
# 5. Cola de descarga: FIFO vs. orden priorizado con el modelo
# --------------------------------------------------------------------------------------
_NO_EN_COLA = ({COL_ESPERA, COL_ES_FRIO, COL_PLANTA} | COLS_FUGA
               | ({COL_TM} if COL_TON != COL_TM else set()))
COLS_COLA = ["EP"] + [c for c in COLUMNAS if c not in _NO_EN_COLA]
for _extra in (COL_HORA, COL_TON):
    if _extra not in COLS_COLA:
        COLS_COLA.append(_extra)

VALORES_BASE = {c: POR_COLUMNA[c].get("valor") for c in COLUMNAS}
VALORES_BASE.setdefault(COL_HORA, 8.0)
VALORES_BASE.setdefault(COL_TON, 200.0)

# Ejemplo ilustrativo de una cola de Chimbote (3 líneas): mezcla de embarcaciones con y sin frío.
# TDC ponderado ≈ TDC A + 2,5 h (mediana de la data); el resto de variables toma la mediana del train.
_EJ = [  # EP, hora de arribo, TVN al arribo, TDC A, toneladas, flota, frío
    ("EP_01", 6.0, 22.0, 10.0, 300.0, "TERCERO", "SIN_DATO"),
    ("EP_02", 6.3, 18.5, 8.0, 350.0, "PROPIO C/FRIO", "RC"),
    ("EP_03", 6.7, 26.5, 15.0, 180.0, "TERCERO", "SIN_DATO"),
    ("EP_04", 7.0, 20.0, 9.0, 280.0, "PROPIO C/FRIO", "RC"),
    ("EP_05", 7.2, 24.0, 13.0, 220.0, "PROPIO S/FRIO", "SE"),
    ("EP_06", 7.5, 27.5, 17.0, 150.0, "TERCERO", "SIN_DATO"),
    ("EP_07", 7.8, 19.0, 7.5, 320.0, "PROPIO C/FRIO", "RC"),
    ("EP_08", 8.0, 25.0, 14.0, 200.0, "TERCERO", "SIN_DATO"),
    ("EP_09", 8.3, 21.5, 11.0, 260.0, "PROPIO S/FRIO", "SF"),
    ("EP_10", 8.6, 26.0, 16.0, 170.0, "TERCERO", "SIN_DATO"),
]
EJEMPLOS = [{"EP": ep, COL_HORA: hora, "TVN Arrib": tvn, "TDC A": tdc, "TDC pond Calas": tdc + 2.5,
             COL_TON: ton, "Flota": flota, COL_FRIO: frio} for ep, hora, tvn, tdc, ton, flota, frio in _EJ]


def fila_por_defecto(**cambios) -> dict:
    fila = {c: VALORES_BASE.get(c) for c in COLS_COLA}
    for col, valor in cambios.items():
        if col not in fila:
            continue
        if es_categoria(col) and opciones(col) and valor not in opciones(col):
            continue
        fila[col] = valor
    return fila


def cola_ejemplo() -> pd.DataFrame:
    return pd.DataFrame([fila_por_defecto(**e) for e in EJEMPLOS], columns=COLS_COLA)


def normalizar_tabla(tabla) -> pd.DataFrame:
    df = tabla.copy() if isinstance(tabla, pd.DataFrame) else pd.DataFrame(tabla)
    for col in COLS_COLA:
        if col not in df.columns:
            df[col] = VALORES_BASE.get(col)
    df = df[COLS_COLA].replace("", np.nan).dropna(how="all").reset_index(drop=True)
    return df


def validar_cola(df: pd.DataFrame) -> list[str]:
    errores = []
    for n, fila in df.iterrows():
        ep = "" if pd.isna(fila["EP"]) else str(fila["EP"]).strip()
        ref = f"Fila {n + 1} ({ep or 'sin EP'})"
        if not ep:
            errores.append(f"{ref}: falta el nombre de la embarcación.")
        for col in COLS_COLA[1:]:
            if es_categoria(col):
                valor = a_categoria(col, fila[col])
                if opciones(col) and valor not in opciones(col):
                    errores.append(f"{ref}: {col} = '{valor}' no es una categoría del entrenamiento "
                                   f"({', '.join(opciones(col))}).")
            else:
                try:
                    if np.isnan(a_float(fila[col])) and col in OBLIGATORIAS:
                        errores.append(f"{ref}: falta {col}.")
                except ValueError as e:
                    errores.append(f"{ref}: {col} → {e}")
        try:
            if not a_float(fila[COL_HORA]) >= 0:
                errores.append(f"{ref}: falta la hora de arribo.")
            if not a_float(fila[COL_TON]) > 0:
                errores.append(f"{ref}: el tonelaje ({COL_TON}) debe ser mayor que 0.")
        except ValueError:
            pass  # ya reportado arriba
    return errores


def fila_para_modelo(df: pd.DataFrame, i: int, espera: float, planta) -> dict:
    fila = {c: df.at[i, c] for c in COLS_COLA if c != "EP"}
    if COL_PLANTA in COLUMNAS:
        fila[COL_PLANTA] = planta  # una cola = una planta
    hora = a_float(df.at[i, COL_HORA])
    fila[COL_HORA] = hora % 24.0  # la cola admite horas > 24 (día siguiente)
    if COL_DIA in fila and hora >= 24:
        fila[COL_DIA] = (a_float(fila[COL_DIA]) + hora // 24) % 7
    if COL_TM in COLS_FIRMA and COL_TON != COL_TM:
        fila[COL_TM] = fila[COL_TON]  # antes de descargar solo se conoce lo declarado
    fila[COL_ESPERA] = float(espera)
    return fila  # las columnas con fuga (COLS_FUGA) no se envían: el modelo las imputa


def entrada_modelo(df: pd.DataFrame, esperas, planta) -> pd.DataFrame:
    """Una fila por embarcación (en el orden de df) con la espera indicada, lista para el modelo."""
    try:
        return armar_df([fila_para_modelo(df, i, e, planta) for i, e in enumerate(esperas)])
    except ValueError as e:
        raise gr.Error(f"Revise la cola: {e}")


def predecir_con_espera(df: pd.DataFrame, esperas, planta):
    """TVN estimado de cada embarcación con su espera, y el DataFrame exacto que entró al modelo."""
    entrada = entrada_modelo(df, esperas, planta)
    preds = predecir_df(entrada)
    if COL_ESPERA not in COLS_FIRMA:  # modelo sin Esp: regla de la guía (TVN + 0,68 mg/h × espera)
        preds = preds + TASA_GUIA_MG_H * np.asarray(esperas, dtype=float)
    return preds, entrada


def curvas_de_cola(df: pd.DataFrame, planta, malla: np.ndarray) -> np.ndarray:
    """Curva TVN(espera) de cada embarcación en la malla del optimizador (una sola llamada al modelo)."""
    base = entrada_modelo(df, [0.0] * len(df), planta)
    if COL_ESPERA not in COLS_FIRMA:
        return predecir_df(base)[:, None] + TASA_GUIA_MG_H * malla[None, :]
    return opt.construir_curvas(predecir_df, base, COL_ESPERA, malla)


def evaluar_orden(df, orden, llegada, duracion, toneladas, n_lineas, planta) -> dict:
    """Simula un orden y estima con el modelo el TVN de cada embarcación con su espera acumulada."""
    inicio, fin, linea = opt.simular(orden, llegada, duracion, n_lineas)
    espera = inicio - llegada
    preds, entrada = predecir_con_espera(df, espera, planta)
    registros = entrada.to_dict("records")
    pasos = []
    for posicion, i in enumerate(orden, start=1):
        est = float(preds[i])
        inf, sup = intervalo(est)
        pasos.append({"orden": posicion, "i": i, "linea": int(linea[i]) + 1, "inicio": float(inicio[i]),
                      "fin": float(fin[i]), "espera": float(espera[i]), "estimado": est, "inferior": inf,
                      "superior": sup, "decision": decidir(est, sup)[0], "entrada": registros[i]})
    return {"pasos": pasos, "objetivo": opt.objetivo(preds, toneladas, espera, UMBRAL, ESPERA_MAX),
            "indicadores": indicadores(preds, toneladas, espera, fin)}


def indicadores(preds, toneladas, espera, fin) -> dict:
    sobre = np.asarray(preds) > UMBRAL
    return {"tvn_pond": float((preds * toneladas).sum() / toneladas.sum()), "n_sobre": int(sobre.sum()),
            "tm_sobre": float(toneladas[sobre].sum()), "espera_media": float(np.mean(espera)),
            "espera_max": float(np.max(espera)), "fin_total": float(np.max(fin))}


def resumen_html(fifo: dict, reco: dict, metodo: str, n_eps: int, n_lineas: int, planta) -> str:
    tm_salvadas = fifo["tm_sobre"] - reco["tm_sobre"]
    usd = tm_salvadas * DIF_USD_TM
    color, fondo = COLORES["NORMAL"]

    def tarjeta(titulo, d, estilo):
        return (f'<div style="padding:12px;border-radius:8px;{estilo}">'
                f'<div style="font-size:.8rem;color:#475569;">{html.escape(titulo)}</div>'
                f'<div style="font-size:1.3rem;font-weight:700;color:#0f172a;">{d["tvn_pond"]:.2f} mg N/100 g</div>'
                f'<div style="font-size:.82rem;color:#0f172a;">EPs &gt; {UMBRAL:.0f}: <b>{d["n_sobre"]}</b> · '
                f'TM &gt; {UMBRAL:.0f}: <b>{d["tm_sobre"]:.0f}</b><br>Espera media {d["espera_media"]:.1f} h · '
                f'máxima {d["espera_max"]:.1f} h<br>Fin de toda la descarga: {d["fin_total"]:.1f} h</div></div>')

    if metodo == "FIFO":
        nota = "Ningún orden alternativo mejora a FIFO con este modelo: se recomienda el orden de llegada."
    else:
        nota = f"Orden obtenido por: <b>{html.escape(metodo)}</b>."
    tope = f" · espera máxima {float(ESPERA_MAX):.0f} h" if ESPERA_MAX is not None else ""
    return (
        f'<div style="border:1px solid #e2e8f0;border-radius:12px;padding:16px;background:#fff;color:#0f172a;">'
        f'<div style="font-weight:700;margin-bottom:10px;">{html.escape(str(planta))} · {n_eps} EPs · '
        f'{n_lineas} línea(s) a {VEL_TPH:.0f} TM/h{tope} · TVN promedio ponderado por TM</div>'
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;">'
        f'{tarjeta("Orden de llegada (FIFO)", fifo, "background:#f8fafc;border-left:4px solid #94a3b8;")}'
        f'{tarjeta("Orden recomendado (optimizado con el modelo)", reco, f"background:{fondo};border-left:4px solid {color};")}'
        f'</div><div style="margin-top:10px;font-size:.85rem;color:#334155;">{nota} TM que conservan Super Prime '
        f'frente a FIFO: <b>{tm_salvadas:+.0f}</b> ≈ <b>US$ {usd:+,.0f}</b> (a US$ {DIF_USD_TM:.0f}/TM). '
        f'La decisión final la toma el jefe de turno.</div></div>'
    )


def calcular_cola(tabla, n_lineas, planta, hora_decision=None):
    df = normalizar_tabla(tabla)
    if df.empty:
        raise gr.Error("La cola está vacía.")
    if len(df) > MAX_COLA:
        raise gr.Error(f"La cola tiene {len(df)} filas; el máximo es {MAX_COLA}.")
    errores = validar_cola(df)
    if COL_PLANTA in COLUMNAS and opciones(COL_PLANTA) and planta not in opciones(COL_PLANTA):
        errores.insert(0, f"Planta '{planta}' no es una categoría del entrenamiento.")
    if errores:
        raise gr.Error("Corrija la tabla antes de calcular: " + " | ".join(errores[:8]))
    n_lineas = max(1, min(MAX_LINEAS, int(n_lineas)))
    arribo = np.array([a_float(v) for v in df[COL_HORA]])
    toneladas = np.array([a_float(v) for v in df[COL_TON]])
    duracion = toneladas / VEL_TPH
    # Hora de decisión: las líneas quedan libres desde ese momento. Quien arribó antes ya acumula espera
    # (llegada negativa); vacío = el primer arribo de la cola.
    try:
        ahora = a_float(hora_decision)
    except ValueError:
        raise gr.Error("La hora de decisión debe ser un número de horas (misma escala que el arribo).")
    if np.isnan(ahora):
        ahora = float(arribo.min())
    llegada = arribo - ahora

    malla = opt.malla_para(llegada, duracion)
    curvas = curvas_de_cola(df, planta, malla)
    candidatos = opt.optimizar(llegada, duracion, toneladas, curvas, n_lineas, UMBRAL, malla=malla,
                               espera_maxima=ESPERA_MAX, limite_s=LIMITE_OPT_S)
    # Se evalúa cada candidato con el modelo (no con las curvas) y gana el mejor; en empate, FIFO.
    evaluados = {nombre: evaluar_orden(df, orden, llegada, duracion, toneladas, n_lineas, planta)
                 for nombre, orden in candidatos.items()}
    metodo = opt.mejor_candidato({nombre: ev["objetivo"] for nombre, ev in evaluados.items()})
    reco = evaluados[metodo]

    registrar([registro_de(p["entrada"], f"cola_{n_lineas}_lineas", str(df.at[p["i"], "EP"]).strip(),
                           p["estimado"], p["inferior"], p["superior"], p["decision"]) for p in reco["pasos"]])

    salida = pd.DataFrame([{
        "Orden": p["orden"], "EP": str(df.at[p["i"], "EP"]).strip(), "Línea": p["linea"],
        "TM": round(toneladas[p["i"]], 1), "Arribo_h": round(arribo[p["i"]], 2),
        "Inicio_h": round(p["inicio"] + ahora, 2), "Fin_h": round(p["fin"] + ahora, 2), "Espera_h": round(p["espera"], 2), "TVN_estimado": round(p["estimado"], 1),
        "IC80": f'{p["inferior"]:.1f} – {p["superior"]:.1f}', "Decisión": p["decision"],
    } for p in reco["pasos"]])
    for ind in (evaluados["FIFO"]["indicadores"], reco["indicadores"]):
        ind["fin_total"] += ahora  # hora absoluta en que termina toda la descarga
    resumen = resumen_html(evaluados["FIFO"]["indicadores"], reco["indicadores"], metodo, len(df), n_lineas, planta)
    return salida, resumen, RUTA_LOG


def contador(df: pd.DataFrame) -> str:
    return f"**{len(df)} / {MAX_COLA} EPs en cola.** Edite cualquier celda antes de calcular."


def agregar_fila(tabla):
    df = normalizar_tabla(tabla)
    if len(df) >= MAX_COLA:
        return df, f"**Cola al máximo ({MAX_COLA} EPs).**"
    hora = 8.0
    if len(df):
        try:
            ultima = a_float(df[COL_HORA].iloc[-1])
            if not np.isnan(ultima):
                hora = ultima + 0.5
        except ValueError:
            pass
    nueva = pd.DataFrame([fila_por_defecto(EP=f"EP_NUEVA_{len(df) + 1:02d}", **{COL_HORA: hora})], columns=COLS_COLA)
    df = pd.concat([df, nueva], ignore_index=True)
    return df, contador(df)


def restaurar_ejemplo():
    df = cola_ejemplo()
    return df, contador(df)


def importar_archivo(archivo):
    ruta = archivo if isinstance(archivo, str) else getattr(archivo, "name", str(archivo))
    try:
        crudo = pd.read_csv(ruta) if ruta.lower().endswith(".csv") else pd.read_excel(ruta)
    except Exception as e:
        raise gr.Error(f"No se pudo leer el archivo: {e}")
    faltantes = [c for c in COLS_COLA if c not in crudo.columns]
    df = normalizar_tabla(crudo).head(MAX_COLA)
    nota = f" Columnas completadas con valores por defecto: {', '.join(faltantes)}." if faltantes else ""
    return df, contador(df) + nota


# --------------------------------------------------------------------------------------
# 6. Interfaz
# --------------------------------------------------------------------------------------
def banner_html() -> str:
    # color con !important en línea: el tema de Gradio fuerza el color del texto dentro de gr.HTML
    blanco = "color:#ffffff !important;"
    if ERROR_MODELO:
        estado = (f'<div style="margin-top:10px;padding:10px;border-radius:8px;background:#fee2e2;'
                  f'color:#b91c1c !important;font-weight:700;">El modelo no se cargó: la app no puede estimar. '
                  f'Causa: {html.escape(ERROR_MODELO)}</div>')
    else:
        estado = (f'<div style="margin-top:6px;font-size:.85rem;{blanco}">Modelo MLflow cargado desde '
                  f'modelo/ · uuid {html.escape(UUID_MODELO)} · intervalo 80 %: {html.escape(ORIGEN_IC)}</div>')
    return (f'<div style="background:linear-gradient(135deg,#0f172a,#1e3a8a);{blanco}padding:18px 22px;'
            f'border-radius:14px;"><div style="font-size:1.4rem;font-weight:800;{blanco}">{html.escape(TITULO)}</div>'
            f'<div style="font-size:.9rem;{blanco}">Umbral {UMBRAL:.0f} mg N/100 g · {VEL_TPH:.0f} TM/h por '
            f'línea · 1 a {MAX_LINEAS} líneas · hasta {MAX_COLA} EPs</div>{estado}</div>')


DERIVA_FRIO = COL_ES_FRIO in COLUMNAS and COL_FRIO in COLUMNAS  # es_con_frio se calcula desde Frio


def componente(campo: dict):
    etiqueta = campo.get("etiqueta", campo["columna"])
    if campo.get("tipo") == "categoria":
        return gr.Dropdown(choices=campo.get("opciones", []), value=campo.get("valor"), label=etiqueta)
    info = f"Rango de entrenamiento: {campo['min']:g} – {campo['max']:g}" if "min" in campo and "max" in campo else None
    editable = not (DERIVA_FRIO and campo["columna"] == COL_ES_FRIO)
    return gr.Number(value=campo.get("valor"), label=etiqueta, info=info, interactive=editable)


with gr.Blocks(title=TITULO) as demo:
    gr.HTML(banner_html())

    with gr.Tab("1. Embarcación"):
        gr.Markdown(f"Ingrese los datos al arribo. **{POR_COLUMNA.get(COL_ESPERA, {}).get('etiqueta', COL_ESPERA)}**"
                    " permite simular cuánto esperaría la embarcación antes de descargar.")
        entradas = {}
        with gr.Row():
            with gr.Column(scale=3):
                for inicio in range(0, len(CAMPOS), 3):
                    with gr.Row():
                        for campo in CAMPOS[inicio:inicio + 3]:
                            entradas[campo["columna"]] = componente(campo)
                btn_estimar = gr.Button("Estimar TVN a la descarga", variant="primary")
            with gr.Column(scale=2):
                salida_html = gr.HTML()
                salida_tvn = gr.Number(value=None, label="TVN estimado (mg N/100 g)", interactive=False)
                salida_ic = gr.Textbox(label="Intervalo 80 %", interactive=False)
                salida_dec = gr.Textbox(label="Decisión", interactive=False)

        if DERIVA_FRIO:  # es_con_frio se deriva de Frio (solo RC = 1)
            entradas[COL_FRIO].change(es_con_frio, inputs=entradas[COL_FRIO], outputs=entradas[COL_ES_FRIO])

    with gr.Tab("2. Cola de descarga"):
        gr.Markdown("Hora de arribo en horas desde las 00:00 del día de inicio (valores > 24 = día siguiente). "
                    f"La duración de cada descarga es {COL_TON} ÷ {VEL_TPH:.0f} TM/h (velocidad objetivo). "
                    "El TVN de cada embarcación lo estima el modelo con su espera **acumulada** desde el arribo "
                    "hasta el inicio de su descarga; el optimizador prueba órdenes y recomienda el que deja menos "
                    "TM sobre el umbral y, después, el menor TVN promedio. Nunca recomienda algo peor que FIFO" + (f" (con tope de {float(ESPERA_MAX):.0f} h de espera, el tope manda primero)." if ESPERA_MAX is not None else ".") )
        with gr.Row():
            _plantas = opciones(COL_PLANTA)
            planta = gr.Dropdown(choices=_plantas or [PLANTA_DEF],
                                 value=PLANTA_DEF if (not _plantas or PLANTA_DEF in _plantas) else _plantas[0],
                                 label="Planta de la cola")
            lineas = gr.Slider(minimum=1, maximum=MAX_LINEAS, step=1, value=LINEAS_DEF,
                               label="Líneas de descarga en paralelo")
            hora_decision = gr.Number(value=None, label="Hora de decisión (h, misma escala que el arribo)",
                                      info="Las líneas quedan libres desde esta hora; quien arribó antes ya "
                                           "acumula espera. Vacío = hora del primer arribo.")
            archivo = gr.File(label=f"Importar cola (.csv o .xlsx, columnas: {', '.join(COLS_COLA)})",
                              file_types=[".csv", ".xlsx"])
        with gr.Row():
            btn_agregar = gr.Button("+ Añadir EP")
            btn_ejemplo = gr.Button("Restaurar ejemplo")
            texto_contador = gr.Markdown(contador(cola_ejemplo()))
        tabla_cola = gr.Dataframe(value=cola_ejemplo(), interactive=True, label="Cola de embarcaciones")
        btn_cola = gr.Button("Calcular orden de descarga", variant="primary")
        resumen_cola = gr.HTML()
        tabla_resultado = gr.Dataframe(label="Orden recomendado y TVN estimado a la descarga", interactive=False)

        btn_agregar.click(agregar_fila, inputs=tabla_cola, outputs=[tabla_cola, texto_contador])
        btn_ejemplo.click(restaurar_ejemplo, inputs=None, outputs=[tabla_cola, texto_contador])
        archivo.upload(importar_archivo, inputs=archivo, outputs=[tabla_cola, texto_contador])

    with gr.Tab("3. Reglas y registro"):
        gr.Markdown(
            f"- **Umbral:** {UMBRAL:.0f} mg N/100 g. URGENTE si el estimado lo supera; ATENCIÓN si el estimado "
            f"supera {UMBRAL - MARGEN_ATENCION:.0f} o el límite superior del intervalo supera el umbral; "
            "NORMAL en otro caso.\n"
            f"- **Intervalo 80 %:** {ORIGEN_IC}.\n"
            "- **Frío:** solo el código `RC` cuenta como con frío.\n"
            f"- **Orden de cola (optimizador.py):** se calcula la curva TVN(espera) de cada embarcación con el "
            "modelo, se simulan las líneas a la velocidad configurada y se comparan FIFO, un orden voraz y una "
            "búsqueda local desde cada uno. Gana el que deja menos TM sobre el umbral y luego el menor TVN "
            "promedio ponderado; en empate se mantiene FIFO"
            + (f". Con tope de espera ({float(ESPERA_MAX):.0f} h), primero se respeta el tope.\n"
               if ESPERA_MAX is not None else ".\n") +
            "- El modelo apoya la decisión; **la decisión final la toma el jefe de turno**.\n"
            f"- Cada consulta se registra en `{RUTA_LOG}` con todas sus variables (monitoreo de drift y de error real)."
        )
        btn_log = gr.DownloadButton(label=f"Descargar {RUTA_LOG}", value=obtener_log)

    # Eventos principales (al final para que btn_log ya exista y se actualice tras cada registro).
    btn_estimar.click(fn=predecir, inputs=[entradas[c] for c in COLUMNAS],
                      outputs=[salida_tvn, salida_ic, salida_dec, salida_html, btn_log], api_name="predecir")
    btn_cola.click(calcular_cola, inputs=[tabla_cola, lineas, planta, hora_decision], outputs=[tabla_resultado, resumen_cola, btn_log])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
