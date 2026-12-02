import os
import json
from datetime import datetime
import numpy as np
import pandas as pd
import gradio as gr

CONFIG_PATH = "config_app.json"
MODEL_DIR = "modelo"
LOG_CSV = "inferencias.csv"

DEFAULT_CONFIG = {
    "nombre_app": "DATASA",
    "titulo_app": "DATASA — Estimación de TVBN y Priorización de Descarga",
    "umbral_tvn_mg": 30.0,
    "velocidad_descarga_tph_por_ep": 120.0,
    "max_eps_paralelo": 3,
    "max_eps_cola": 20,
    "intervalo_80_margen_abs": 2.8,
    "regla_frio": "Solo Frio == 'RC' es con frio (1); todo lo demas (incluidos vacios y TERCERO) es sin frio (0).",
}


def cargar_config(path: str = CONFIG_PATH) -> dict:
    cfg = DEFAULT_CONFIG.copy()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for k, v in data.items():
                    if k != "campos":
                        cfg[k] = v
        except Exception:
            pass
    return cfg


CFG = cargar_config()
UMBRAL_TVN_MG = 30.0
VEL_TPH_POR_EP = float(CFG.get("velocidad_descarga_tph_por_ep", 120.0))
MAX_EPS = int(CFG.get("max_eps_paralelo", 3))
MAX_COLA = 20
MARGEN_IC80 = float(CFG.get("intervalo_80_margen_abs", 2.8))


def es_con_frio_regla(frio_val) -> int:
    if frio_val is None or (isinstance(frio_val, float) and np.isnan(frio_val)):
        return 0
    return 1 if str(frio_val).strip().upper() == "RC" else 0


FEATURE_COLS = [
    "TVN Arrib", "TDC A", "TDC pond Calas", "Tvn/Tdc A",
    "TM", "Decl", "uso_bod_pct", "hora_arrib_h", "mes_arrib", "dia_sem_arrib",
    "Esp", "Calas", "<12 %", "Munid%", "Peso (gr)", "Talla (cm)", "es_con_frio",
    "PLANTA", "Flota", "Frio",
]


class RespaldoDATASA:
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        preds = []
        for _, row in df.iterrows():
            tvn_a = float(row.get("TVN Arrib", 20.0))
            tdc_a = float(row.get("TDC A", 12.0))
            talla = float(row.get("Talla (cm)", 12.0))
            cam_12 = float(row.get("<12 %", 20.0))
            con_frio = int(row.get("es_con_frio", es_con_frio_regla(row.get("Frio", ""))))

            factor_frio = 0.35 if con_frio == 1 else 1.0
            factor_tdc = max(0.4, 1.0 + 0.04 * (tdc_a - 11.0))
            factor_talla = 1.0 + max(0.0, (12.0 - talla) * 0.04) + 0.003 * max(0.0, cam_12 - 15.0)
            incremento = 1.8 * factor_frio * factor_tdc * factor_talla
            preds.append(max(1.0, tvn_a + incremento))
        return np.array(preds, dtype=float)


def cargar_modelo_datasa(model_dir: str = MODEL_DIR):
    if not os.path.exists(model_dir):
        return RespaldoDATASA(), "Respaldo activo (carpeta 'modelo/' no encontrada)"
    try:
        import mlflow
        import mlflow.sklearn

        try:
            modelo = mlflow.sklearn.load_model(model_dir)
            return modelo, f"MLflow sklearn cargado desde '{model_dir}/'"
        except Exception:
            modelo = mlflow.pyfunc.load_model(model_dir)
            return modelo, f"MLflow pyfunc cargado desde '{model_dir}/'"
    except Exception as e:
        return RespaldoDATASA(), f"Respaldo activo (aviso de versión: {e})"


MODELO_DATASA, ESTADO_MODELO = cargar_modelo_datasa()


def construir_fila_feature(
    tvn_arrib: float, tdc_a: float, tdc_pond_calas: float, tm: float, decl: float,
    uso_bod_pct: float, hora_arrib_h: float, mes_arrib: int, dia_sem_arrib: int,
    esp: float, calas: float, camaroncillo_12: float, munida_pct: float,
    peso_gr: float, talla_cm: float, planta: str, flota: str, frio: str,
) -> pd.DataFrame:
    frio_limpio = "SIN_DATO" if (frio is None or str(frio).strip() == "") else str(frio).strip()
    es_frio = float(es_con_frio_regla(frio_limpio))
    tdc_safe = tdc_a if abs(tdc_a) > 1e-3 else 1.0
    ratio_tvn_tdc = float(tvn_arrib) / float(tdc_safe)

    fila = {
        "TVN Arrib": float(tvn_arrib),
        "TDC A": float(tdc_a),
        "TDC pond Calas": float(tdc_pond_calas),
        "Tvn/Tdc A": ratio_tvn_tdc,
        "TM": float(tm),
        "Decl": float(decl),
        "uso_bod_pct": float(uso_bod_pct),
        "hora_arrib_h": float(hora_arrib_h),
        "mes_arrib": float(mes_arrib),
        "dia_sem_arrib": float(dia_sem_arrib),
        "Esp": float(esp),
        "Calas": float(calas),
        "<12 %": float(camaroncillo_12),
        "Munid%": float(munida_pct),
        "Peso (gr)": float(peso_gr),
        "Talla (cm)": float(talla_cm),
        "es_con_frio": es_frio,
        "PLANTA": str(planta).strip(),
        "Flota": str(flota).strip(),
        "Frio": frio_limpio,
    }
    return pd.DataFrame([fila], columns=FEATURE_COLS)


def registrar_inferencia(modo: str, detalle: str, tvn_est: float, estado_alerta: str) -> None:
    nuevo = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "modo": modo,
        "detalle": detalle,
        "tvn_estimado_mg": round(float(tvn_est), 3),
        "umbral_mg": UMBRAL_TVN_MG,
        "estado": estado_alerta,
    }])
    if os.path.exists(LOG_CSV):
        try:
            prev = pd.read_csv(LOG_CSV)
            out = pd.concat([prev, nuevo], ignore_index=True)
        except Exception:
            out = nuevo
    else:
        out = nuevo
    out.to_csv(LOG_CSV, index=False)


def obtener_archivo_log():
    if os.path.exists(LOG_CSV):
        return LOG_CSV
    pd.DataFrame(columns=["timestamp", "modo", "detalle", "tvn_estimado_mg", "umbral_mg", "estado"]).to_csv(LOG_CSV, index=False)
    return LOG_CSV


def proyectar_tvbn_con_espera(
    tvn_base: float, horas_espera: float, tdc_a: float,
    talla_cm: float, cam_12: float, es_con_frio: int,
) -> float:
    if horas_espera <= 0:
        return round(float(tvn_base), 2)
    freno_frio = 0.30 if es_con_frio == 1 else 1.0
    factor_tdc = max(0.5, 1.0 + 0.05 * (tdc_a - 11.0))
    factor_talla = 1.0 + max(0.0, (12.0 - talla_cm) * 0.05) + 0.004 * max(0.0, cam_12 - 15.0)
    tasa_hora = 0.65 * freno_frio * factor_tdc * factor_talla
    return round(float(tvn_base + tasa_hora * horas_espera), 2)


def evaluar_individual(
    ep_nombre, tvn_arrib, tdc_a, tdc_pond_calas, tm, decl, uso_bod_pct,
    hora_arrib_h, mes_arrib, dia_sem_arrib, esp, calas, camaroncillo_12,
    munida_pct, peso_gr, talla_cm, planta, flota, frio, horas_espera_previa
):
    frio_limpio = "SIN_DATO" if (frio is None or str(frio).strip() == "") else str(frio).strip()
    es_frio = es_con_frio_regla(frio_limpio)
    etiqueta_frio = "CON FRÍO (RC = 1)" if es_frio == 1 else "SIN FRÍO (0)"

    df_in = construir_fila_feature(
        tvn_arrib, tdc_a, tdc_pond_calas, tm, decl, uso_bod_pct,
        hora_arrib_h, mes_arrib, dia_sem_arrib, esp, calas, camaroncillo_12,
        munida_pct, peso_gr, talla_cm, planta, flota, frio_limpio
    )
    tvn_base = float(MODELO_DATASA.predict(df_in)[0])
    tvn_final = proyectar_tvbn_con_espera(
        tvn_base, float(horas_espera_previa), float(tdc_a),
        float(talla_cm), float(camaroncillo_12), es_frio
    )

    ic_inf = round(max(0.0, tvn_final - MARGEN_IC80), 2)
    ic_sup = round(tvn_final + MARGEN_IC80, 2)
    horas_descarga = round(max(0.1, float(tm) / VEL_TPH_POR_EP), 2)

    margen_seguro = UMBRAL_TVN_MG - 4.0
    if tvn_final <= margen_seguro and ic_sup <= UMBRAL_TVN_MG:
        estado = "NORMAL"
        color_badge = "#15803d"
        bg_badge = "#dcfce7"
        recomendacion = f"PRIORIDAD NORMAL — Dentro de margen seguro (umbral {UMBRAL_TVN_MG:.1f} mg N/100 g)."
    elif tvn_final <= UMBRAL_TVN_MG:
        estado = "ATENCIÓN"
        color_badge = "#b45309"
        bg_badge = "#fef3c7"
        recomendacion = f"ATENCIÓN CERCA DEL UMBRAL — Asignar línea pronto para no superar {UMBRAL_TVN_MG:.1f} mg N/100 g."
    else:
        estado = "URGENTE"
        color_badge = "#b91c1c"
        bg_badge = "#fee2e2"
        recomendacion = f"URGENTE — Riesgo de superar {UMBRAL_TVN_MG:.1f} mg N/100 g; descargar de inmediato."

    registrar_inferencia(
        modo="Individual",
        detalle=f"EP={ep_nombre} | Planta={planta} | Flota={flota} | Frio={frio_limpio} ({es_frio}) | TM={tm}",
        tvn_est=tvn_final,
        estado_alerta=estado,
    )

    tarjeta_html = (
        f'<div style="border:1px solid #e2e8f0; border-radius:12px; padding:16px; background:#ffffff; margin-top:8px;">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">'
        f'<div><span style="font-size:1.15rem; font-weight:700; color:#0f172a;">{ep_nombre}</span>'
        f'<span style="color:#475569; margin-left:8px;">{planta} · {flota} · <b>{etiqueta_frio}</b></span></div>'
        f'<span style="background:{bg_badge}; color:{color_badge}; font-weight:700; padding:4px 12px; border-radius:999px; font-size:0.85rem;">{estado}</span>'
        f'</div>'
        f'<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:12px; margin-top:14px;">'
        f'<div style="background:#f8fafc; padding:10px 12px; border-radius:8px;">'
        f'<div style="font-size:0.8rem; color:#64748b;">TVBN estimado a descarga</div>'
        f'<div style="font-size:1.3rem; font-weight:700; color:#0f172a;">{tvn_final:.2f} <span style="font-size:0.85rem; font-weight:500;">mg N/100 g</span></div>'
        f'<div style="font-size:0.78rem; color:#64748b;">IC ~80%: {ic_inf:.2f} – {ic_sup:.2f} | Umbral: {UMBRAL_TVN_MG:.1f}</div>'
        f'</div>'
        f'<div style="background:#f8fafc; padding:10px 12px; border-radius:8px;">'
        f'<div style="font-size:0.8rem; color:#64748b;">Duración descarga (@ {VEL_TPH_POR_EP:.0f} TON/H)</div>'
        f'<div style="font-size:1.3rem; font-weight:700; color:#0f172a;">{horas_descarga:.2f} h</div>'
        f'<div style="font-size:0.78rem; color:#64748b;">Carga declarada: {float(tm):.1f} TM</div>'
        f'</div>'
        f'</div>'
        f'<div style="margin-top:12px; padding:10px 12px; background:{bg_badge}; color:{color_badge}; border-radius:8px; font-weight:600;">{recomendacion}</div>'
        f'</div>'
    )
    return tarjeta_html, f"{tvn_final:.2f} mg N/100 g", f"{horas_descarga:.2f} h", estado


COLA_INICIAL = [
    ["EP_ALFA", 24.5, 14.5, 260.0, 8.0, 11.2, 35.0, "SIN_DATO", "Chimbote", "TERCERO"],
    ["EP_BETA", 18.0, 9.5, 310.0, 8.5, 13.4, 8.0, "RC", "Chimbote", "PROPIA"],
    ["EP_GAMMA", 27.0, 16.0, 190.0, 9.0, 10.8, 45.0, "", "Chicama", "TERCERO"],
    ["EP_DELTA", 21.0, 12.0, 240.0, 9.5, 12.1, 15.0, "RC", "Chicama", "PROPIA"],
    ["EP_EPSILON", 25.8, 15.2, 210.0, 10.0, 11.4, 30.0, "TERCERO", "Chimbote", "TERCERO"],
]

COLA_HEADERS = [
    "EP", "TVN_Arrib", "TDC_A", "TM", "Hora_Arrib_h",
    "Talla_cm", "Camaroncillo_pct", "Frio", "Planta", "Flota"
]


def _normalizar_df_cola(tabla_cola) -> pd.DataFrame:
    if isinstance(tabla_cola, pd.DataFrame):
        df = tabla_cola.copy()
    else:
        df = pd.DataFrame(tabla_cola, columns=COLA_HEADERS)
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def agregar_fila_ep(tabla_cola):
    df = _normalizar_df_cola(tabla_cola)
    n_actual = len(df)
    if n_actual >= MAX_COLA:
        return df.head(MAX_COLA), f"**Cola al máximo ({MAX_COLA} / {MAX_COLA} EPs).** No se pueden agregar más filas."

    ultima_hora = 8.0
    if n_actual > 0:
        try:
            ultima_hora = round(float(df["Hora_Arrib_h"].iloc[-1]) + 0.5, 2)
        except Exception:
            ultima_hora = 8.0 + 0.5 * n_actual

    nueva = pd.DataFrame([[
        f"EP_NUEVA_{n_actual + 1:02d}", 22.0, 13.0, 220.0, ultima_hora,
        12.0, 20.0, "SIN_DATO", "Chimbote", "TERCERO"
    ]], columns=COLA_HEADERS)

    df_out = pd.concat([df, nueva], ignore_index=True)
    return df_out, f"**{len(df_out)} / {MAX_COLA} EPs en cola.** Edita los valores directamente en la nueva fila."


def restaurar_cola_ejemplo():
    df = pd.DataFrame(COLA_INICIAL, columns=COLA_HEADERS)
    return df, f"**{len(df)} / {MAX_COLA} EPs en cola** (5 embarcaciones de ejemplo cargadas)."


def cargar_archivo_cola(archivo):
    if archivo is None:
        df = pd.DataFrame(COLA_INICIAL, columns=COLA_HEADERS)
        return df, f"**{len(df)} / {MAX_COLA} EPs en cola.**"
    try:
        ruta = archivo.name if hasattr(archivo, "name") else str(archivo)
        if ruta.lower().endswith(".csv"):
            df = pd.read_csv(ruta)
        else:
            df = pd.read_excel(ruta)

        renombres = {
            "TVN Arrib": "TVN_Arrib",
            "TDC A": "TDC_A",
            "hora_arrib_h": "Hora_Arrib_h",
            "Talla (cm)": "Talla_cm",
            "<12 %": "Camaroncillo_pct",
            "PLANTA": "Planta",
        }
        df = df.rename(columns=renombres)
        for col in COLA_HEADERS:
            if col not in df.columns:
                df[col] = "" if col in ["EP", "Frio", "Planta", "Flota"] else 0.0

        df = df[COLA_HEADERS].head(MAX_COLA).copy()
        df["Frio"] = df["Frio"].fillna("SIN_DATO").replace("", "SIN_DATO")
        return df, f"Archivo importado: **{len(df)} / {MAX_COLA} EPs en cola.** Puedes editar cualquier celda antes de calcular."
    except Exception as e:
        df = pd.DataFrame(COLA_INICIAL, columns=COLA_HEADERS)
        return df, f"No se pudo leer el archivo ({e}). Se mantienen **{len(df)} / {MAX_COLA} EPs**."


def _simular_secuencia(df_sec: pd.DataFrame, num_eps: int) -> tuple[pd.DataFrame, float, int]:
    disponibilidad_ep = [0.0] * num_eps
    filas_out = []
    tvns_finales = []
    tms_list = []
    alertas_count = 0

    for orden, (_, r) in enumerate(df_sec.iterrows(), start=1):
        ep = str(r.get("EP", f"EP_{orden}")).strip() or f"EP_{orden}"
        tvn_a = float(r.get("TVN_Arrib") or 20.0)
        tdc_a = float(r.get("TDC_A") or 12.0)
        tm = max(1.0, float(r.get("TM") or 200.0))
        hora_a = float(r.get("Hora_Arrib_h") or 8.0)
        talla = float(r.get("Talla_cm") or 12.0)
        cam_12 = float(r.get("Camaroncillo_pct") or 20.0)
        frio_val = r.get("Frio", "SIN_DATO")
        planta = str(r.get("Planta") or "Chimbote").strip()
        flota = str(r.get("Flota") or "TERCERO").strip()

        es_frio = es_con_frio_regla(frio_val)
        frio_txt = "RC (Con frío)" if es_frio == 1 else f"{str(frio_val).strip() or 'SIN_DATO'} (Sin frío)"

        idx_ep = int(np.argmin(disponibilidad_ep))
        inicio_descarga = max(hora_a, disponibilidad_ep[idx_ep])
        espera_h = round(max(0.0, inicio_descarga - hora_a), 2)
        duracion_h = tm / VEL_TPH_POR_EP
        fin_descarga = inicio_descarga + duracion_h
        disponibilidad_ep[idx_ep] = fin_descarga

        df_feat = construir_fila_feature(
            tvn_arrib=tvn_a, tdc_a=tdc_a, tdc_pond_calas=tdc_a + 0.5,
            tm=tm, decl=tm, uso_bod_pct=75.0, hora_arrib_h=hora_a,
            mes_arrib=11, dia_sem_arrib=2, esp=3.0, calas=2.0,
            camaroncillo_12=cam_12, munida_pct=1.0, peso_gr=talla,
            talla_cm=talla, planta=planta, flota=flota,
            frio=("RC" if es_frio == 1 else (str(frio_val).strip() or "SIN_DATO")),
        )
        tvn_base = float(MODELO_DATASA.predict(df_feat)[0])
        tvn_est = proyectar_tvbn_con_espera(tvn_base, espera_h, tdc_a, talla, cam_12, es_frio)

        supera = tvn_est > UMBRAL_TVN_MG
        if supera:
            alertas_count += 1

        tvns_finales.append(tvn_est)
        tms_list.append(tm)

        filas_out.append({
            "Orden": orden,
            "EP": ep,
            "Línea_EP": f"EP-{idx_ep + 1}",
            "Condición_Frío": frio_txt,
            "Espera_h": espera_h,
            "Inicio_h": round(inicio_descarga, 2),
            "Fin_h": round(fin_descarga, 2),
            "TVN_Arrib": round(tvn_a, 2),
            "TVN_Est_Descarga": tvn_est,
            "Supera_30": "SÍ" if supera else "NO",
        })

    total_tm = sum(tms_list)
    tvn_pond = float(np.sum(np.array(tvns_finales) * np.array(tms_list)) / total_tm) if total_tm > 0 else 0.0
    return pd.DataFrame(filas_out), round(tvn_pond, 2), alertas_count


def optimizar_cola(tabla_cola, num_eps: int):
    num_eps = max(1, min(MAX_EPS, int(num_eps)))
    df_orig = _normalizar_df_cola(tabla_cola)
    df_orig = df_orig[df_orig["EP"].astype(str).str.strip() != ""].head(MAX_COLA).reset_index(drop=True)
    if df_orig.empty:
        return pd.DataFrame(), "<p>No hay embarcaciones en la cola para simular.</p>"

    def _sanear_talla(val) -> float:
        t = float(val or 12.0)
        if t > 50.0:
            t = t / 10.0
        return max(5.0, min(35.0, t))

    df_clean = df_orig.copy()
    df_clean["Talla_cm"] = df_clean["Talla_cm"].apply(_sanear_talla)

    _, tvn_fifo, alertas_fifo = _simular_secuencia(df_clean, num_eps)

    disponibilidad_ep = [0.0] * num_eps
    pendientes = df_clean.copy().reset_index(drop=True)
    pendientes["_idx"] = pendientes.index
    secuencia_opt_indices = []

    while not pendientes.empty:
        idx_linea = int(np.argmin(disponibilidad_ep))
        t_libre = disponibilidad_ep[idx_linea]

        disponibles = pendientes[pendientes["Hora_Arrib_h"].astype(float) <= t_libre]
        if disponibles.empty:
            proxima_llegada = float(pendientes["Hora_Arrib_h"].astype(float).min())
            t_libre = max(t_libre, proxima_llegada)
            disponibilidad_ep[idx_linea] = t_libre
            disponibles = pendientes[pendientes["Hora_Arrib_h"].astype(float) <= t_libre]

        puntajes = []
        for _, r in disponibles.iterrows():
            tvn_a = float(r.get("TVN_Arrib") or 20.0)
            tdc_a = float(r.get("TDC_A") or 12.0)
            tm = max(1.0, float(r.get("TM") or 200.0))
            hora_a = float(r.get("Hora_Arrib_h") or 8.0)
            talla = float(r.get("Talla_cm") or 12.0)
            cam_12 = float(r.get("Camaroncillo_pct") or 20.0)
            es_frio = es_con_frio_regla(r.get("Frio", "SIN_DATO"))

            espera_actual = max(0.0, t_libre - hora_a)
            freno_frio = 0.30 if es_frio == 1 else 1.0
            factor_tdc = max(0.5, 1.0 + 0.05 * (tdc_a - 11.0))
            factor_talla = 1.0 + max(0.0, (12.0 - talla) * 0.05) + 0.004 * max(0.0, cam_12 - 15.0)
            tasa_hora = 0.65 * freno_frio * factor_tdc * factor_talla

            tvn_proyectado = tvn_a + tasa_hora * espera_actual
            cercania_umbral = 1.5 if tvn_proyectado <= UMBRAL_TVN_MG else 0.5
            prioridad = (tasa_hora * (tm / 100.0)) * cercania_umbral + 0.15 * max(0.0, tvn_proyectado - 24.0)
            puntajes.append((prioridad, -hora_a, int(r["_idx"])))

        puntajes.sort(reverse=True)
        elegido_idx = puntajes[0][2]
        secuencia_opt_indices.append(elegido_idx)

        fila_elegida = pendientes[pendientes["_idx"] == elegido_idx].iloc[0]
        tm_elegida = max(1.0, float(fila_elegida.get("TM") or 200.0))
        disponibilidad_ep[idx_linea] = t_libre + (tm_elegida / VEL_TPH_POR_EP)
        pendientes = pendientes[pendientes["_idx"] != elegido_idx]

    df_opt = df_clean.loc[secuencia_opt_indices].reset_index(drop=True)
    df_resultado, tvn_opt, alertas_opt = _simular_secuencia(df_opt, num_eps)

    registrar_inferencia(
        modo=f"Batch_{num_eps}_EP_v2",
        detalle=f"N={len(df_clean)} EPs | FIFO TVN={tvn_fifo} (>30: {alertas_fifo}) -> Opt v2 TVN={tvn_opt} (>30: {alertas_opt})",
        tvn_est=tvn_opt,
        estado_alerta="URGENTE" if alertas_opt > 0 else "NORMAL",
    )

    reduccion_alertas = alertas_fifo - alertas_opt
    delta_tvn = tvn_opt - tvn_fifo
    color_opt = "#15803d" if alertas_opt <= alertas_fifo and delta_tvn <= 0 else "#b45309"
    bg_opt = "#dcfce7" if alertas_opt <= alertas_fifo and delta_tvn <= 0 else "#fef3c7"

    resumen_html = (
        f'<div style="border:1px solid #e2e8f0; border-radius:12px; padding:16px; background:#ffffff; margin:10px 0;">'
        f'<div style="font-weight:700; font-size:1.05rem; color:#0f172a; margin-bottom:10px;">'
        f'Resultado de simulación v2 ({len(df_clean)} EPs · {num_eps} líneas en paralelo @ {VEL_TPH_POR_EP:.0f} TON/H)</div>'
        f'<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px;">'
        f'<div style="background:#f8fafc; padding:12px; border-radius:8px; border-left:4px solid #94a3b8;">'
        f'<div style="font-size:0.8rem; color:#64748b;">Orden de llegada (FIFO)</div>'
        f'<div style="font-size:1.25rem; font-weight:700; color:#334155;">{tvn_fifo:.2f} mg N/100 g</div>'
        f'<div style="font-size:0.82rem; color:#475569;">EPs sobre 30 mg N/100 g: <b>{alertas_fifo}</b></div>'
        f'</div>'
        f'<div style="background:{bg_opt}; padding:12px; border-radius:8px; border-left:4px solid {color_opt};">'
        f'<div style="font-size:0.8rem; color:{color_opt}; font-weight:600;">Secuencia priorizada DATASA v2</div>'
        f'<div style="font-size:1.25rem; font-weight:700; color:#0f172a;">{tvn_opt:.2f} mg N/100 g</div>'
        f'<div style="font-size:0.82rem; color:#0f172a;">EPs sobre 30 mg N/100 g: <b>{alertas_opt}</b> (reducción: {reduccion_alertas:+d} · ΔTVBN: {delta_tvn:+.2f})</div>'
        f'</div>'
        f'</div>'
        f'</div>'
    )
    return df_resultado, resumen_html


CUSTOM_CSS = """
.gradio-container { max-width: 1220px !important; margin: auto; }
.header-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #ffffff;
    padding: 20px 24px;
    border-radius: 14px;
    margin-bottom: 14px;
}
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 10px;
    margin-top: 12px;
}
.kpi-pill {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 0.85rem;
}
"""

with gr.Blocks(title=CFG.get("titulo_app", "DATASA"), css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
    gr.HTML(
        f'<div class="header-banner">'
        f'<div style="font-size:1.5rem; font-weight:800; letter-spacing:-0.01em;">{CFG.get("titulo_app", "DATASA — Estimación de TVBN y Priorización de Descarga")}</div>'
        f'<div style="font-size:0.9rem; opacity:0.9; margin-top:4px;">Soporte de decisión operativa en descarga de materia prima · Modelo: <code>{ESTADO_MODELO}</code></div>'
        f'<div class="kpi-strip">'
        f'<div class="kpi-pill"><b>Umbral TVBN:</b> {UMBRAL_TVN_MG:.1f} mg N/100 g</div>'
        f'<div class="kpi-pill"><b>Capacidad línea:</b> {VEL_TPH_POR_EP:.0f} TON/H (1 a {MAX_EPS} EPs)</div>'
        f'<div class="kpi-pill"><b>Cola máxima:</b> hasta {MAX_COLA} embarcaciones</div>'
        f'<div class="kpi-pill"><b>Regla frío:</b> solo <code>Frio == \'RC\'</code> = 1</div>'
        f'</div>'
        f'</div>'
    )

    with gr.Tab("1. Optimizador de Cola (1 a 3 líneas · hasta 20 EPs)"):
        with gr.Row():
            with gr.Column(scale=2):
                num_eps_input = gr.Slider(
                    minimum=1, maximum=MAX_EPS, step=1, value=2,
                    label="Líneas de descarga activas en paralelo (120 TON/H por línea)",
                    info="Selecciona cuántas chatas/líneas operan simultáneamente (1 a 3)."
                )
            with gr.Column(scale=2):
                with gr.Accordion("Opcional: Importar cola desde Excel (.xlsx) o CSV (.csv)", open=False):
                    archivo_cola = gr.File(
                        label="Sube un archivo con hasta 20 EPs (opcional; también puedes tipear directo en la tabla)",
                        file_types=[".xlsx", ".xls", ".csv"],
                    )

        with gr.Row():
            btn_add_ep = gr.Button("+ Añadir EP (máx. 20)", variant="secondary")
            btn_reset_ep = gr.Button("Restaurar 5 de ejemplo", variant="secondary")
            contador_cola_md = gr.Markdown(f"**5 / {MAX_COLA} EPs en cola.** Edita cualquier celda o añade filas bajo demanda.")

        cola_df = gr.Dataframe(
            headers=COLA_HEADERS,
            value=COLA_INICIAL,
            datatype=["str", "number", "number", "number", "number", "number", "number", "str", "str", "str"],
            row_count=(1, MAX_COLA),
            column_count=(len(COLA_HEADERS), "fixed"),
            interactive=True,
            label="Cola de embarcaciones (edita directo en las celdas; usa '+ Añadir EP' para agregar hasta 20)",
        )

        btn_add_ep.click(fn=agregar_fila_ep, inputs=[cola_df], outputs=[cola_df, contador_cola_md])
        btn_reset_ep.click(fn=restaurar_cola_ejemplo, inputs=[], outputs=[cola_df, contador_cola_md])
        archivo_cola.change(fn=cargar_archivo_cola, inputs=[archivo_cola], outputs=[cola_df, contador_cola_md])

        btn_opt = gr.Button("Calcular orden óptimo de descarga", variant="primary", size="lg")
        resumen_cola_html = gr.HTML()
        salida_cola_df = gr.Dataframe(label="Programación recomendada y TVBN estimado a la descarga")

        btn_opt.click(
            fn=optimizar_cola,
            inputs=[cola_df, num_eps_input],
            outputs=[salida_cola_df, resumen_cola_html],
        )

    with gr.Tab("2. Evaluación Individual de Embarcación"):
        gr.Markdown("#### Identificación y condición de conservación")
        with gr.Row():
            ep_nombre = gr.Textbox(value="EP_PRUEBA_01", label="Embarcación (EP)")
            planta = gr.Dropdown(choices=["Chimbote", "Chicama", "Pisco", "Malabrigo"], value="Chimbote", label="Planta")
            flota = gr.Dropdown(choices=["PROPIA", "TERCERO"], value="TERCERO", label="Flota")
            frio = gr.Textbox(value="SIN_DATO", label="Código Frío (solo 'RC' = con frío)")

        gr.Markdown("#### Calidad al arribo y biometría de captura")
        with gr.Row():
            tvn_arrib = gr.Number(value=22.0, label="TVN al arribo (mg N/100 g)")
            tdc_a = gr.Number(value=13.5, label="TDC al arribo (tiempo de captura)")
            tdc_pond_calas = gr.Number(value=14.0, label="TDC ponderado calas (tiempo de captura)")
            talla_cm = gr.Number(value=11.5, label="Talla (cm)")
            peso_gr = gr.Number(value=11.5, label="Peso (gr)")
            camaroncillo_12 = gr.Number(value=25.0, label="Camaroncillo <12 %")

        gr.Markdown("#### Operación, descarga y tiempo de espera")
        with gr.Row():
            tm = gr.Number(value=240.0, label="TM descarga")
            decl = gr.Number(value=240.0, label="Declarado (TM)")
            uso_bod_pct = gr.Number(value=75.0, label="% Uso bodega")
            horas_espera_previa = gr.Number(value=1.5, label="Espera previa estimada (h)")

        with gr.Accordion("Parámetros adicionales de cala y arribo", open=False):
            with gr.Row():
                hora_arrib_h = gr.Number(value=8.0, label="Hora de arribo (0-24 h)")
                mes_arrib = gr.Number(value=11, label="Mes (1-12)")
                dia_sem_arrib = gr.Number(value=2, label="Día semana (0=Lun..6=Dom)")
                esp = gr.Number(value=3.0, label="Esp")
                calas = gr.Number(value=2.0, label="Calas")
                munida_pct = gr.Number(value=1.0, label="Munida%")

        btn_eval = gr.Button("Estimar TVBN a la descarga", variant="primary", size="lg")
        resumen_ind_html = gr.HTML()

        with gr.Row():
            out_tvn = gr.Textbox(label="TVBN estimado", interactive=False)
            out_dur = gr.Textbox(label="Tiempo descarga (@ 120 TON/H)", interactive=False)
            out_est = gr.Textbox(label="Estado", interactive=False)

        btn_eval.click(
            fn=evaluar_individual,
            inputs=[
                ep_nombre, tvn_arrib, tdc_a, tdc_pond_calas, tm, decl, uso_bod_pct,
                hora_arrib_h, mes_arrib, dia_sem_arrib, esp, calas, camaroncillo_12,
                munida_pct, peso_gr, talla_cm, planta, flota, frio, horas_espera_previa
            ],
            outputs=[resumen_ind_html, out_tvn, out_dur, out_est],
        )

    with gr.Tab("3. Reglas Operativas y Registro"):
        gr.Markdown(
            "### Reglas operativas implementadas en DATASA\n"
            "- **Umbral crítico TVBN:** `30.0 mg N/100 g`.\n"
            "- **Condición de frío:** Únicamente `Frio == 'RC'` se clasifica como con frío (`1`); valores vacíos, `SIN_DATO` y `TERCERO` se procesan como sin frío (`0`).\n"
            "- **Capacidad de descarga:** Cada línea descarga a `120 TON/H`, con configuración de `1` a `3` líneas en paralelo y colas dinámicas de hasta `20` EPs.\n"
            "- **Variables excluidas:** No utiliza `SST` ni `Grasa`."
        )
        btn_descargar_log = gr.DownloadButton(
            label="Descargar historial de pruebas (inferencias.csv)",
            value=obtener_archivo_log,
        )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)