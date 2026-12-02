# Revisión técnica del despliegue — Grupo 5 · TASA (TVN, regresión)

**Fecha:** 2026-12-02 · **Alcance:** `app.py`, `config_app.json`, `modelo/`, estructura del repositorio y `MAREAS.xlsx`,
contrastados con la *Guía para el alumno*, la *Guía de despliegue del modelo* y *Despliegue con Gradio y Codespaces*.

> **Cómo se revisó:** análisis estático del código y perfilado de `MAREAS.xlsx` (9 010 mareas, 50 columnas).
> **No se ejecutó** `python app.py` ni el notebook de despliegue (no hay Python en el equipo de revisión), así que los
> puntos de Gradio marcados con *(verificar)* deben confirmarse en el Codespace o con `revisar_contrato()`.

---

## 1. Resumen

| Nivel | Qué es | Cantidad |
|---|---|---|
| 🔴 Bloqueante | Hace fallar `revisar_contrato()` / `probar_app()` o invalida el modelo | 7 |
| 🟠 Importante | Pasa la prueba pero el resultado de negocio es incorrecto o engañoso | 8 |
| 🟡 Menor | Calidad, presentación, higiene del repositorio | 6 |

**Lo más grave no es la app, es el modelo:** la columna `Tvn/Tdc A` de `MAREAS.xlsx` contiene la variable objetivo
(`TVN Des`) disfrazada. El modelo actual tiene **fuga de información** y sus métricas no son creíbles. Hay que
**reentrenar** antes de corregir la interfaz; si no, se arregla una app que sirve un modelo inválido.

---

## 2. 🔴 Bloqueantes

### B1 · Fuga de la variable objetivo en `Tvn/Tdc A` (modelo inválido)

Verificado fila a fila en `MAREAS.xlsx`:

| Comprobación | Resultado |
|---|---|
| `Tvn/Tdc A` == `TVN Arrib / TDC A` (lo que el nombre sugiere) | **8 de 8 379** filas |
| `Tvn/Tdc A` == `TVN Des / TDC D` (objetivo ÷ TDC a la descarga) | **7 665 de 8 616** filas (89 %) |
| `TDC D` ≈ `TDC A + Esp` | 8 559 de 8 625 filas |
| `TVN Des` reconstruido como `Tvn/Tdc A × (TDC A + Esp)` | error absoluto mediano **0,000**; p80 = 0,20 mg |

Es decir, con tres columnas de entrada (`Tvn/Tdc A`, `TDC A`, `Esp`) el modelo puede **recalcular exactamente el
objetivo** en el 80 % de las filas. El `input_example.json` confirma que se entrenó con la columna cruda
(fila 1: 21,2 / 4,4 = 4,82, pero el ejemplo trae 3,549).

Consecuencias:
- El margen del intervalo del 80 % (`intervalo_80_margen_abs: 1.407`) y el RMSE/MAE del informe están inflados por la fuga.
- **Desfase entrenamiento/producción:** `app.py` calcula `Tvn/Tdc A = TVN Arrib / TDC A`, una definición distinta de
  la que vio el modelo. En producción el modelo recibe una variable que nunca vio.
- Incumple la *Guía para el alumno* (Grupo 5: "usar solo variables conocidas **al arribo**") y el criterio
  *Metodología — sin fuga* de la rúbrica.

**Acción:** retirar `Tvn/Tdc A` de las variables (o recalcularla en el notebook del proyecto como
`TVN Arrib / TDC A` y documentarlo), reentrenar los tres enfoques, volver a exportar `modelo/` y `config_app.json`
desde el notebook de despliegue y actualizar métricas e intervalo en el informe.

### B2 · Falta `api_name="predecir"`

Ningún evento declara `api_name="predecir"`. La *Guía de despliegue §6.2* lo exige para consumir la app desde Colab
con `gradio_client` (Parte 7 / Fase 7). `revisar_contrato()` lo marca con ✘ y `probar_app()` no encuentra el endpoint.

**Acción:** crear una función `predecir(...)` que reciba **exactamente** las variables de `config_app.json → campos`,
en ese orden, devuelva el valor estimado y esté conectada con `api_name="predecir"`. La pestaña de cola y la de
evaluación individual pueden reutilizarla, pero el endpoint debe ser "limpio".

### B3 · La respuesta de la app no coincide con el modelo directo

`evaluar_individual()` toma la predicción del modelo y le **suma** `proyectar_tvbn_con_espera()` (una fórmula
manual: 0,65 mg/h × factores de frío, TDC y talla). Con el valor por defecto `horas_espera_previa = 1.5`, la salida
siempre difiere de `modelo.predict(df)`. `probar_app()` compara contra el modelo directo → **falla**.

Además es **doble conteo**: `Esp` (variable del modelo) *ya es* la espera entre arribo e inicio de descarga
(verificado: `Esp ≈ (Inic D − H Arrib)` en horas). El modelo ya aprendió el efecto de la espera; sumarle otra
espera encima lo cuenta dos veces.

**Acción:** eliminar `proyectar_tvbn_con_espera()` y el campo `horas_espera_previa`. Para simular la espera,
pasar las horas de espera en la columna `Esp` y llamar al modelo.

### B4 · Modelo de respaldo silencioso (`RespaldoDATASA`)

Si `mlflow` falla al cargar `modelo/`, la app **sigue funcionando con una fórmula inventada** y solo lo indica en un
texto pequeño del encabezado. Incumple dos requisitos de §6.2: "carga el modelo con
`mlflow.pyfunc.load_model("modelo")`" y "muestra un mensaje claro si el modelo falla". En la demo, un error de
versiones pasaría desapercibido y se mostrarían cifras que no salen del modelo.

**Acción:** borrar `RespaldoDATASA`. Cargar con `mlflow.pyfunc.load_model("modelo")` (no `mlflow.sklearn` primero).
Si falla, la app debe arrancar mostrando un error visible y las predicciones deben devolver
`"El modelo no está disponible: <causa>"`.

### B5 · Categorías que el modelo nunca vio

| Variable | Entrenamiento (`config_app.json` / data) | `app.py` |
|---|---|---|
| `PLANTA` | Callao, Chimbote, Malabrigo, P. Sur, Pacifico Centro, Samanco, Supe, Vegueta | Chimbote, **Chicama**, **Pisco**, Malabrigo |
| `Flota` | PROPIO C/FRIO, PROPIO S/FRIO, TERCERO | **PROPIA**, TERCERO |
| `Frio` | CA, CH, GF, IN, RC, SE, SF, SIN_DATO | **`gr.Textbox` libre**; en la cola se usa **"TERCERO"**, que no es un código de frío |

"Chicama" y "Pisco" son **zonas**, no plantas. La firma de MLflow no valida categorías: el modelo recibe un valor
desconocido y, según el `OneHotEncoder`, o lanza error o predice como si la variable no existiera — ambos casos
están mal. §6.2: "Categóricas solo con `gr.Dropdown` y las categorías del entrenamiento".

**Acción:** construir los `gr.Dropdown` leyendo `opciones` desde `config_app.json`. En la tabla de cola,
validar Planta/Flota/Frío contra esas listas antes de predecir y rechazar la fila con mensaje claro.

### B6 · El repositorio no parte de la plantilla `tfi-despliegue`

El repositorio es una copia de la **Sesión 12 (retención bancaria)**, no de `tfi-despliegue`:
- Falta **`app_generico.py`** (plan B obligatorio de la *Guía §2* y Fase 6). Sin él no hay contingencia el día de la demo.
- `README.md` y `.devcontainer/devcontainer.json` ("Retención bancaria", "App del banco") son de la S12.
- Nombre del repositorio: debe ser `tfi-<grupo>-<proyecto>` (p. ej. `tfi-grupo5-tasa`).

**Acción:** crear el repositorio desde `github.com/arnaldo-ramirez-ml/tfi-despliegue` (Use this template) y subir
ahí `modelo/`, `app.py` y `config_app.json`. Agregar al docente como colaborador.

### B7 · `config_app.json` no es el generado por el notebook

Le faltan campos que la Parte 3 genera (`residuo_inferior`, `residuo_superior`, `control`, `paso`) y tiene
etiquetas editadas a mano con errores (ver I6). La *Guía §5 Etapa B* pide que el intervalo salga de
`residuo_inferior`/`residuo_superior` y que las variables se **copien** de este archivo, no se escriban de memoria.
`app_generico.py` también depende de él.

**Acción:** regenerarlo con la Parte 3 tras reentrenar (B1); personalizar solo `etiqueta` vía el diccionario
`ETIQUETAS` (Fase 3, paso 2).

---

## 3. 🟠 Importantes

| # | Hallazgo | Dónde | Acción |
|---|---|---|---|
| I1 | **El orden "optimizado" no usa el modelo.** La prioridad se calcula con `TVN Arrib` + fórmula manual; el modelo solo se usa después para reportar. La guía pide demostrar que *el orden del modelo* supera al FIFO | `optimizar_cola()` | Para cada candidato, predecir con el modelo `TVN Des` con `Esp = espera si se descarga ahora` y priorizar por riesgo de superar 30 |
| I2 | **Simulación distinta a la de la guía.** La guía fija `TVN final = TVN estimado al arribo + 0,68 mg/h × espera`; la app usa 0,65 × factores inventados | `proyectar_tvbn_con_espera`, `optimizar_cola` | Usar 0,68 mg/h para la comparación FIFO/modelo/LLM del informe, o justificar otra tasa con la data |
| I3 | **Valores fijos en la cola:** `mes_arrib=11`, `dia_sem_arrib=2`, `uso_bod_pct=75`, `Esp=3`, `Calas=2`, `Munid%=1`, `TDC pond = TDC A + 0,5` | `_simular_secuencia()` | Tomar mes y día de la fecha real; exponer o justificar el resto; `Esp` debe ser la espera simulada |
| I4 | **Error:** `peso_gr=talla` (el peso recibe la talla) | `_simular_secuencia()` línea ~383 | Agregar columna `Peso_gr` a la cola o usar la mediana del entrenamiento (12,29 g) |
| I5 | **Variables posiblemente posteriores al arribo:** `TM` es el tonelaje **descargado** (difiere de `Decl` ~9 %: mediana `Desc/Decl` = 0,914); `uso_bod_pct` podría derivarse de `TM`. Biometría (`<12 %`, `Peso`, `Talla`, `Munid%`) — confirmar con planta si se mide al arribo o en la descarga | Modelo | Usar `Decl` en lugar de `TM`; documentar en el informe cuándo se conoce cada variable |
| I6 | **Etiquetas erróneas:** `TDC` es **horas desde la captura** (rango 0,5–55,7 h y `TDC D = TDC A + Esp`), no °C como dice `config_app.json`. `<12 %` es **% de juveniles** (anchoveta < 12 cm), no "camaroncillo". `Esp` aparece sin explicar: es la **espera (h)** | `config_app.json`, `app.py` | Corregir etiquetas; el jefe de turno debe entender cada campo |
| I7 | **Umbral y cola fijos en código:** `UMBRAL_TVN_MG = 30.0` y `MAX_COLA = 20` ignoran `config_app.json`; el default de margen (2,8) no coincide con el del archivo (1,407) | inicio de `app.py` | Leer todo de `config_app.json`; un solo origen de verdad |
| I8 | **Registro insuficiente para monitoreo:** `inferencias.csv` guarda un texto `detalle`, no las variables de entrada. Con eso no se puede medir *drift* ni error real vs. estimado (requisito de monitoreo del Grupo 5) | `registrar_inferencia()` | Registrar una columna por variable de entrada + predicción + intervalo + decisión + versión del modelo |

---

## 4. 🟡 Menores

- **M1 · Gradio 6.32 *(verificar)*:** en Gradio 6, `theme` y `css` se pasan a `demo.launch(...)`, no a `gr.Blocks(...)`.
  `gr.Dataframe(row_count=(1, MAX_COLA))` usa un formato de tupla que espera `"fixed"`/`"dynamic"` como segundo
  elemento. Revisar `app.log` al arrancar.
- **M2 · `_sanear_talla`** acepta 5–35 cm y divide entre 10 si > 50; la data va de 9,2 a 15,5 cm (config: 7–18).
  Validar contra `min`/`max` de `config_app.json` y avisar en vez de corregir en silencio.
- **M3 · Regla de frío confusa:** el texto dice "incluidos vacíos y TERCERO", pero TERCERO es un valor de `Flota`, no
  de `Frio`. Además `es_con_frio` es redundante con `Frio` (información duplicada en el modelo). 59 % de `Frio`
  está vacío en la data.
- **M4 · 20 variables:** la guía sugiere ≤ 15. Candidatas a retirar: `Tvn/Tdc A` (B1), `es_con_frio` (M3), `TM` (I5).
- **M5 · Calidad de datos a reportar en el informe:** `Esp` con 3 valores negativos (mín. −32,2); `Vel` con valores
  absurdos (±1,6 × 10¹⁷); 245 mareas sin `TVN Arrib`; 13 % de mareas con `TVN Des` > 30.
- **M6 · `inferencias.csv`** trae pruebas viejas (`Batch_2_EP` sin `_v2`). Vaciarlo antes de la demo para que la
  evidencia corresponda a la versión final.

---

## 5. Confidencialidad (el repositorio es público)

La *Guía §4.3* advierte que `input_example.json` y `serving_input_example.json` contienen **tres filas reales** de
entrenamiento, y `config_app.json` lista las plantas. Son datos operativos de TASA. Confirmar con la empresa que
pueden publicarse; si no, reemplazar los ejemplos por filas sintéticas antes de subir. **No subir `MAREAS.xlsx`.**

---

## 6. Plan de corrección (en este orden)

1. **Notebook del proyecto:** quitar `Tvn/Tdc A` (o recalcularla con datos del arribo), cambiar `TM` por `Decl`,
   quitar `es_con_frio`, confirmar biometría al arribo. Reentrenar línea base (FIFO / mediana), modelo interpretable
   y modelo de mayor capacidad con partición 2025-I / 2025-II. Actualizar tabla comparativa y métricas.
2. **Notebook de despliegue, Partes 1–4:** regenerar `modelo/` y `config_app.json`; ajustar etiquetas con `ETIQUETAS`.
3. **Parte 5:** regenerar `app.py` con `generar_prompt(...)` (ver §7) y pasar `revisar_contrato()` sin ✘ y
   `probar_app()` con 5 de 5 coincidencias. Registrar cada intento en la tabla de intentos (va al informe).
4. **Repositorio nuevo** desde `tfi-despliegue` con `app_generico.py`; subir las tres piezas; probar el plan B.
5. **Codespace:** `python app.py`, puerto 7860 público, consumir desde Colab (Parte 7), capturas fechadas.
6. **Informe:** documentar la fuga encontrada y corregida (suma en *Metodología* y *Reflexión sobre IA*), y simular
   FIFO vs. modelo vs. LLM sobre 15 colas reales de 2025-II con la regla de 0,68 mg/h.

---

## 7. Textos sugeridos para `generar_prompt(...)`

```python
texto = generar_prompt(cfg, ETIQUETAS,
    usuario="El jefe de turno de la planta, que decide en tiempo real el orden de descarga "
            "de las embarcaciones que esperan en la poza, desde una PC o el celular.",
    diseno="Dos pestañas. (1) 'Embarcación': campos agrupados en 'Arribo' y 'Captura y biometría'; "
           "a la derecha, el TVN estimado a la descarga en grande con su intervalo del 80 % y la "
           "decisión con color. El campo Esp se rotula 'Horas de espera previstas hasta la descarga'. "
           "(2) 'Cola': tabla de hasta 20 embarcaciones; para cada una se predice con el modelo usando "
           "Esp = espera simulada; se compara FIFO vs. orden priorizado por el modelo (TVN promedio y "
           "cuántas superan 30). Categóricas con listas desplegables. Textos en español.",
    regla="Unidad mg N/100 g con 1 decimal; intervalo con residuo_inferior y residuo_superior. "
          "Si el límite superior del intervalo es ≤ 26: 'Prioridad normal'. Si el estimado es ≤ 30 "
          "pero el límite superior supera 26: 'Atención: asignar línea pronto'. Si el estimado supera "
          "30: 'Urgente: descargar de inmediato'. La decisión final la toma el jefe de turno.")
```

El bloque de requisitos técnicos lo agrega el notebook: **no editarlo**. Si el diseño de la cola complica la prueba,
mantener la pestaña "Embarcación" con `api_name="predecir"` como función simple y dejar la cola como función aparte.

---

## 8. Checklist contra las guías

| Requisito | Fuente | Estado |
|---|---|---|
| Modelo campeón en MLflow con alias `champion` y 3 ejecuciones | Despliegue §1 | ⚪ No verificable aquí (notebook no incluido) |
| `modelo/` con versiones exactas | Despliegue §1 | ✅ Presente (MLflow 3.18.0, sklearn 1.6.1, Python 3.13) |
| Sin fuga / solo variables al arribo | Alumno §4.3 G5 | ❌ B1, I5 |
| `mlflow.pyfunc.load_model("modelo")` | §6.2 | ❌ B4 |
| DataFrame con columnas exactas, float/str | §6.2 | ✅ `construir_fila_feature` |
| Categóricas solo con `gr.Dropdown` y categorías de entrenamiento | §6.2 | ❌ B5 |
| Aplica regla de negocio | §6.2 | 🟠 Sí, pero sobre un valor que no es el del modelo (B3) |
| `api_name="predecir"` con entradas en orden | §6.2 | ❌ B2 |
| Registra cada consulta en `inferencias.csv` | §6.2 | 🟠 Sí, sin variables de entrada (I8) |
| Mensaje claro si el modelo falla | §6.2 | ❌ B4 |
| `launch(server_name="0.0.0.0", server_port=7860)` | §6.2 | ✅ |
| Solo gradio, mlflow, pandas, numpy y estándar | §6.2 | ✅ (`openpyxl` hará falta si se importa .xlsx: agregarlo a `requirements.txt`) |
| Intervalo del 80 % desde `residuo_inferior/superior` | Despliegue Etapa B | ❌ B7 |
| `app_generico.py` (plan B) | Despliegue §2 | ❌ B6 |
| Repositorio `tfi-<grupo>-<proyecto>` desde la plantilla | Fase 5 | ❌ B6 |
| Simulación de colas históricas FIFO vs. modelo, en TVN y US$ | Alumno §4.3 G5 | 🟠 I1, I2 |
| Sesgo: flota propia vs. terceros, tamaño de embarcación | Alumno §4.3 G5 | ⚪ No visible en el repo; incluir en informe |
