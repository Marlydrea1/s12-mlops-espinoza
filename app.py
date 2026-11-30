import os
import json
from datetime import datetime
import numpy as np
import pandas as pd
import gradio as gr

# ==============================================================================
# 1. CONFIGURACIÓN GENERAL Y REGLAS OPERATIVAS DE DATASA
# ==============================================================================
CONFIG_PATH = "config_app.json"
MODEL_DIR = "modelo"
LOG_CSV = "inferencias.csv"

DEFAULT_CONFIG = {
    "nombre_app": "DATASA",
    "titulo_app": "DATASA — Estimación de TVBN y Priorización de Descarga (120 TON/H por EP)",
    "umbral_tvn_mg": 30.0,
    "velocidad_descarga_tph_por_ep": 120.0,
    "max_eps_paralelo": 3,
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
UMBRAL_TVN_MG = float(CFG.get("umbral_tvn_mg", 30.0))
VEL_TPH_POR_EP = float(CFG.get("velocidad_descarga_tph_por_ep", 120.0))
MAX_EPS = int(CFG.get("max_eps_paralelo", 3))
MARGEN_IC80 = float(CFG.get("intervalo_80_margen_abs", 2.8))


def es_con_frio_regla(frio_val) -> int:
    """Únicamente Frio == 'RC' es con frío (1); todo lo demás es sin frío (0)."""
    if frio_val is None or (isinstance(frio_val, float) and np.isnan(frio_val)):
        return 0
    return 1 if str(frio_val).strip().upper() == "RC" else 0


# ==============================================================================
# 2. CARGA DE MODELO (MLflow / pickle) CON RESPALDO FÍSICO-OPERATIVO
# ==============================================================================
FEATURE_COLS = [
    "TVN Arrib", "TDC A", "TDC pond Calas", "Tvn/Tdc A",
    "TM", "Decl", "uso_bod_pct", "hora_arrib_h", "mes_arrib", "dia_sem_arrib",
    "Esp", "Calas", "<12 %", "Munid%", "Peso (gr)", "Talla (cm)", "es_con_frio",
    "PLANTA", "Flota", "Frio",
]


class RespaldoDATASA:
    """Modelo heurístico de respaldo si no existe 'modelo/' o falla su carga."""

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
        return RespaldoDATASA(), f"Respaldo activo (aviso al cargar '{model_dir}/': {e})"


MODELO_DATASA, ESTADO_MODELO = cargar_modelo_datasa()


def construir_fila_feature(
    tvn_arrib: float,
    tdc_a: float,
    tdc_pond_calas: float,
    tm: float,
    decl: float,
    uso_bod_pct: float,
    hora_arrib_h: float,
    mes_arrib: int,
    dia_sem_arrib: int,
    esp: float,
    calas: float,
    camaroncillo_12: float,
    munida_pct: float,
    peso_gr: float,
    talla_cm: float,
    planta: str,
    flota: str,
    frio: str,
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


def proyectar_tvbn_con_espera(
    tvn_base: float,
    horas_espera: float,
    tdc_a: float,
    talla_cm: float,
    cam_12: float,
    es_con_frio: int,
) -> float:
    """Ajusta el TVBN estimado por el tiempo de espera en cola antes de iniciar descarga."""
    if horas_espera <= 0:
        return round(float(tvn_base), 2)

    # Mayor tasa de incremento si no hay frío (Frio != 'RC'), temperatura alta o talla pequeña / camaroncillo
    freno_frio = 0.30 if es_con_frio == 1 else 1.0
    factor_termico = max(0.5, 1.0 + 0.05 * (tdc_a - 11.0))
    factor_talla = 1.0 + max(0.0, (12.0 - talla_cm) * 0.05) + 0.004 * max(0.0, cam_12 - 15.0)
    tasa_hora = 0.65 * freno_frio * factor_termico * factor_talla
    return round(float(tvn_base + tasa_hora * horas_espera), 2)


# ==============================================================================
# 3. EVALUACIÓN INDIVIDUAL
# ==============================================================================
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
        recomendacion = f"PRIORIDAD NORMAL — Dentro de margen seguro (umbral {UMBRAL_TVN_MG:.1f} mg N/100 g)."
    elif tvn_final <= UMBRAL_TVN_MG:
        estado = "ATENCIÓN"
        recomendacion = f"ATENCIÓN CERCA DEL UMBRAL — Asignar línea pronto para no superar {UMBRAL_TVN_MG:.1f} mg N/100 g."
    else:
        estado = "URGENTE"
        recomendacion = f"URGENTE — Riesgo de superar {UMBRAL_TVN_MG:.1f} mg N/100 g; descargar de inmediato."

    registrar_inferencia(
        modo="Individual",
        detalle=f"EP={ep_nombre} | Planta={planta} | Flota={flota} | Frio={frio_limpio} ({es_frio}) | TM={tm}",
        tvn_est=tvn_final,
        estado_alerta=estado,
    )

    resumen_md = (
        f"### Resultado para **{ep_nombre}** ({planta} · {flota} · {etiqueta_frio})\n"
        f"- **TVBN estimado a la descarga:** **{tvn_final:.2f} mg N/100 g** "
        f"(IC ~80%: `{ic_inf:.2f}` – `{ic_sup:.2f}` mg N/100 g | Umbral: `{UMBRAL_TVN_MG:.1f}` mg N/100 g)\n"
        f"- **Tiempo estimado de descarga (@ {VEL_TPH_POR_EP:.0f} TON/H):** **{horas_descarga:.2f} h** para `{float(tm):.1f}` TM\n"
        f"- **Acción sugerida:** **{recomendacion}**"
    )
    return resumen_md, f"{tvn_final:.2f} mg N/100 g", f"{horas_descarga:.2f} h", estado


# ==============================================================================
# 4. OPTIMIZADOR DE COLA / BATCH (1 A 3 EP @ 120 TON/H)
# ==============================================================================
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


def _simular_secuencia(df_sec: pd.DataFrame, num_eps: int) -> tuple[pd.DataFrame, float, int]:
    """Asigna embarcaciones a num_eps líneas en paralelo (120 TON/H cada una)."""
    disponibilidad_ep = [0.0] * num_eps
    filas_out = []
    tvns_finales = []
    tms_list = []
    alertas_count = 0

    for orden, (_, r) in enumerate(df_sec.iterrows(), start=1):
        ep = str(r.get("EP", f"EP_{orden}")).strip()
        tvn_a = float(r.get("TVN_Arrib", 20.0))
        tdc_a = float(r.get("TDC_A", 12.0))
        tm = max(1.0, float(r.get("TM", 200.0)))
        hora_a = float(r.get("Hora_Arrib_h", 8.0))
        talla = float(r.get("Talla_cm", 12.0))
        cam_12 = float(r.get("Camaroncillo_pct", 20.0))
        frio_val = r.get("Frio", "SIN_DATO")
        planta = str(r.get("Planta", "Chimbote")).strip()
        flota = str(r.get("Flota", "TERCERO")).strip()

        es_frio = es_con_frio_regla(frio_val)
        frio_txt = "RC (Con frío)" if es_frio == 1 else f"{str(frio_val).strip() or 'SIN_DATO'} (Sin frío)"

        # Elegir la línea EP disponible más temprana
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
            f"Supera_{UMBRAL_TVN_MG:.0f}": "SÍ" if supera else "NO",
        })

    total_tm = sum(tms_list)
    tvn_pond = float(np.sum(np.array(tvns_finales) * np.array(tms_list)) / total_tm) if total_tm > 0 else 0.0
    return pd.DataFrame(filas_out), round(tvn_pond, 2), alertas_count


def optimizar_cola(tabla_cola, num_eps: int):
    num_eps = max(1, min(MAX_EPS, int(num_eps)))
    if isinstance(tabla_cola, pd.DataFrame):
        df_orig = tabla_cola.copy()
    else:
        df_orig = pd.DataFrame(tabla_cola, columns=COLA_HEADERS)

    df_orig = df_orig.dropna(how="all").reset_index(drop=True)
    if df_orig.empty:
        return pd.DataFrame(), "No hay embarcaciones en la cola para simular."

    # Simulación FIFO (orden de llegada / tabla original)
    _, tvn_fifo, alertas_fifo = _simular_secuencia(df_orig, num_eps)

    # Prioridad DATASA: mayor TVN al arribo, mayor temperatura/talla pequeña/camaroncillo y sin frío primero
    scores = []
    for _, r in df_orig.iterrows():
        tvn_a = float(r.get("TVN_Arrib", 20.0))
        tdc_a = float(r.get("TDC_A", 12.0))
        talla = float(r.get("Talla_cm", 12.0))
        cam_12 = float(r.get("Camaroncillo_pct", 20.0))
        es_frio = es_con_frio_regla(r.get("Frio", "SIN_DATO"))
        riesgo = (
            tvn_a
            + 0.45 * max(0.0, tdc_a - 10.0)
            + 0.60 * max(0.0, 12.0 - talla)
            + 0.05 * max(0.0, cam_12 - 15.0)
            + (0.0 if es_frio == 1 else 2.5)
        )
        scores.append(riesgo)

    df_opt = df_orig.assign(_riesgo=scores).sort_values(
        by=["_riesgo", "Hora_Arrib_h"], ascending=[False, True]
    ).drop(columns=["_riesgo"]).reset_index(drop=True)

    df_resultado, tvn_opt, alertas_opt = _simular_secuencia(df_opt, num_eps)

    registrar_inferencia(
        modo=f"Batch_{num_eps}_EP",
        detalle=f"N={len(df_orig)} EPs | FIFO TVN={tvn_fifo} (>{UMBRAL_TVN_MG:.0f}: {alertas_fifo}) -> Opt TVN={tvn_opt} (>{UMBRAL_TVN_MG:.0f}: {alertas_opt})",
        tvn_est=tvn_opt,
        estado_alerta="URGENTE" if alertas_opt > 0 else "NORMAL",
    )

    resumen = (
        f"### Comparación de secuencia ({num_eps} EP en paralelo @ {VEL_TPH_POR_EP:.0f} TON/H por EP)\n"
        f"- **Secuencia FIFO (llegada):** TVBN ponderado = **{tvn_fifo:.2f} mg N/100 g** | "
        f"EPs sobre {UMBRAL_TVN_MG:.0f} mg N/100 g: **{alertas_fifo}**\n"
        f"- **Secuencia DATASA (priorizada):** TVBN ponderado = **{tvn_opt:.2f} mg N/100 g** | "
        f"EPs sobre {UMBRAL_TVN_MG:.0f} mg N/100 g: **{alertas_opt}**\n"
        f"- **Regla de frío aplicada:** {CFG.get('regla_frio')}"
    )
    return df_resultado, resumen


# ==============================================================================
# 5. INTERFAZ GRADIO (DATASA)
# ==============================================================================
with gr.Blocks(title=CFG.get("titulo_app", "DATASA")) as demo:
    gr.Markdown(f"# {CFG.get('titulo_app', 'DATASA')}")
    gr.Markdown(
        f"**Estado del modelo:** `{ESTADO_MODELO}` · "
        f"**Umbral TVBN:** `{UMBRAL_TVN_MG:.1f} mg N/100 g` · "
        f"**Velocidad descarga:** `{VEL_TPH_POR_EP:.0f} TON/H` por EP (1 a {MAX_EPS} EP)"
    )

    with gr.Tab("Optimizador de Cola (1 a 3 EP @ 120 TON/H)"):
        num_eps_input = gr.Slider(
            minimum=1, maximum=MAX_EPS, step=1, value=2,
            label="Cantidad de EP / líneas en paralelo (120 TON/H cada una)"
        )
        cola_df = gr.Dataframe(
            headers=COLA_HEADERS,
            value=COLA_INICIAL,
            datatype=["str", "number", "number", "number", "number", "number", "number", "str", "str", "str"],
            row_count=(1, 20),
            column_count=(len(COLA_HEADERS), "fixed"),
            interactive=True,
            label="Cola de embarcaciones (edita celdas o agrega filas; solo Frio == 'RC' es con frío)",
        )
        btn_opt = gr.Button("Calcular orden óptimo de descarga", variant="primary")
        resumen_cola_md = gr.Markdown()
        salida_cola_df = gr.Dataframe(label="Programación recomendada y TVBN estimado a la descarga")

        btn_opt.click(
            fn=optimizar_cola,
            inputs=[cola_df, num_eps_input],
            outputs=[salida_cola_df, resumen_cola_md],
        )

    with gr.Tab("Evaluación Individual"):
        with gr.Row():
            ep_nombre = gr.Textbox(value="EP_PRUEBA_01", label="Embarcación (EP)")
            planta = gr.Dropdown(choices=["Chimbote", "Chicama", "Pisco", "Malabrigo"], value="Chimbote", label="Planta")
            flota = gr.Dropdown(choices=["PROPIA", "TERCERO"], value="TERCERO", label="Flota")
            frio = gr.Textbox(value="SIN_DATO", label="Código Frío (solo 'RC' = con frío)")

        with gr.Row():
            tvn_arrib = gr.Number(value=22.0, label="TVN al arribo (mg N/100 g)")
            tdc_a = gr.Number(value=13.5, label="TDC al arribo (°C)")
            tdc_pond_calas = gr.Number(value=14.0, label="TDC ponderado calas (°C)")
            tm = gr.Number(value=240.0, label="TM descarga")
            decl = gr.Number(value=240.0, label="Declarado (TM)")
            uso_bod_pct = gr.Number(value=75.0, label="% Uso bodega")

        with gr.Row():
            hora_arrib_h = gr.Number(value=8.0, label="Hora de arribo (0-24 h)")
            mes_arrib = gr.Number(value=11, label="Mes (1-12)")
            dia_sem_arrib = gr.Number(value=2, label="Día semana (0=Lun..6=Dom)")
            esp = gr.Number(value=3.0, label="Esp")
            calas = gr.Number(value=2.0, label="Calas")
            camaroncillo_12 = gr.Number(value=25.0, label="<12 %")

        with gr.Row():
            munida_pct = gr.Number(value=1.0, label="Munida%")
            peso_gr = gr.Number(value=11.5, label="Peso (gr)")
            talla_cm = gr.Number(value=11.5, label="Talla (cm)")
            horas_espera_previa = gr.Number(value=1.5, label="Espera previa estimada (h)")

        btn_eval = gr.Button("Estimar TVBN a la descarga", variant="primary")
        resumen_ind_md = gr.Markdown()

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
            outputs=[resumen_ind_md, out_tvn, out_dur, out_est],
        )

    with gr.Tab("Reglas y Configuración"):
        gr.Markdown(
            "### Reglas operativas implementadas\n"
            "- **Frío:** Solo `Frio == 'RC'` se trata como con frío (`1`); vacíos, `SIN_DATO` y `TERCERO` se tratan como sin frío (`0`).\n"
            "- **Capacidad de descarga:** Cada EP descarga a `120 TON/H`, con configuración de `1` a `3` líneas en paralelo.\n"
            "- **Variables excluidas:** No utiliza `SST` ni `Grasa`.\n"
            f"- **Registro de pruebas:** Cada ejecución guarda un registro en `{LOG_CSV}`."
        )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
