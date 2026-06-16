"""
Dashboard Streamlit — Pipeline ETL + EDA + Dashboard
EPH Aglomerado 18 — Santiago del Estero - La Banda

Ejecutar:

    python -m streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import pipeline_etl_eda as pipe


st.set_page_config(
    page_title="Pipeline ETL + EDA — EPH SDE",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Pipeline ETL + EDA + Dashboard")
st.subheader("EPH — Aglomerado 18: Santiago del Estero - La Banda")

st.info(
    "Flujo integrado: descarga de microdatos INDEC, procesamiento ETL, "
    "actualización de historico_SDE.csv, validación de calidad, generación "
    "de gráficos EDA y visualización en Streamlit."
)

st.warning(
    "Alcance territorial: este tablero trabaja con el AGLOMERADO 18 "
    "(Santiago del Estero - La Banda). No estima Santiago Capital por separado. "
    "Los ingresos se presentan en términos nominales; para analizar poder "
    "adquisitivo real se requiere deflactar."
)


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def leer_csv_seguro(ruta: Path) -> pd.DataFrame | None:
    """Lee un CSV si existe; devuelve None si el archivo no está disponible."""
    if ruta.exists():
        return pd.read_csv(ruta)
    return None


def mostrar_imagen(ruta: Path, titulo: str) -> None:
    """Muestra una imagen si existe."""
    if ruta.exists():
        st.image(str(ruta), caption=titulo, use_container_width=True)
    else:
        st.warning(f"No se encontró el gráfico: {ruta.name}")


def descargar_archivo(ruta: Path, etiqueta: str) -> None:
    """Crea un botón de descarga para un archivo existente."""
    if ruta.exists():
        st.download_button(
            label=etiqueta,
            data=ruta.read_bytes(),
            file_name=ruta.name,
            mime="application/octet-stream",
        )


def seleccionar_columnas_existentes(df: pd.DataFrame, columnas: list[str]) -> list[str]:
    """Devuelve solo las columnas existentes en el DataFrame."""
    return [col for col in columnas if col in df.columns]


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("Ejecución del pipeline")

    modo = st.radio(
        "Modo de ejecución",
        [
            "Procesar todos los períodos históricos configurados",
            "Procesar un año completo",
            "Procesar un trimestre",
            "Solo ejecutar EDA sobre histórico existente",
        ],
    )

    anio = st.number_input("Año", min_value=2003, max_value=2030, value=2025)
    trimestre = st.selectbox("Trimestre", options=[1, 2, 3, 4], index=3)
    forzar = st.checkbox("Forzar nueva descarga de ZIP", value=False)

    ejecutar = st.button("Ejecutar pipeline", type="primary")

    st.divider()
    st.caption(
        "Recomendado para la presentación: seleccionar "
        "'Procesar todos los períodos históricos configurados'."
    )


# ============================================================
# EJECUCIÓN
# ============================================================

if ejecutar:
    try:
        with st.spinner("Ejecutando pipeline. Esto puede demorar algunos minutos..."):
            if modo == "Procesar todos los períodos históricos configurados":
                resultado = pipe.ejecutar_pipeline_completo(
                    todos=True,
                    forzar_descarga=forzar,
                )

            elif modo == "Procesar un año completo":
                resultado = pipe.ejecutar_pipeline_completo(
                    anio=int(anio),
                    forzar_descarga=forzar,
                )

            elif modo == "Procesar un trimestre":
                resultado = pipe.ejecutar_pipeline_completo(
                    anio=int(anio),
                    trimestre=int(trimestre),
                    forzar_descarga=forzar,
                )

            else:
                pipe.crear_directorios()
                pipe.configurar_logging()
                resultado = pipe.ejecutar_eda()

        st.success("Pipeline ejecutado correctamente.")

    except Exception as error:
        st.error(f"Ocurrió un error durante la ejecución: {error}")
        st.stop()


# ============================================================
# CARGA DE RESULTADOS EXISTENTES
# ============================================================

ruta_historico = Path("resultados_eph/historico_SDE.csv")
ruta_indicadores = Path("resultados_eph/indicadores_para_dashboard.csv")
ruta_calidad = Path("resultados_eph/reporte_calidad_datos.csv")
ruta_outliers = Path("resultados_eph/reporte_outliers_iqr.csv")
ruta_validaciones = Path("resultados_eph/reporte_validaciones_coherencia.csv")
ruta_resumen = Path("resultados_eph/resumen_hallazgos_eda.txt")

df = leer_csv_seguro(ruta_indicadores)

if df is None:
    df = leer_csv_seguro(ruta_historico)

if df is None:
    st.warning(
        "Todavía no hay resultados para mostrar. Ejecutá el pipeline desde el panel izquierdo."
    )
    st.stop()


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "Resumen",
        "EDA visual",
        "Calidad de datos",
        "Validaciones",
        "Hallazgos",
        "Indicadores operativos futuros",
        "Descargas",
    ]
)


with tab1:
    st.header("Resumen general")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Períodos", len(df))

    if "n_personas_muestra" in df.columns:
        col2.metric(
            "Personas promedio",
            f"{df['n_personas_muestra'].mean():.0f}",
        )

    if "n_hogares_muestra" in df.columns:
        col3.metric(
            "Hogares promedio",
            f"{df['n_hogares_muestra'].mean():.0f}",
        )

    if "poblacion_expandida_total" in df.columns:
        col4.metric(
            "Población expandida promedio",
            f"{df['poblacion_expandida_total'].mean():,.0f}",
        )

    st.write("### Vista ejecutiva de indicadores")

    columnas_resumen = seleccionar_columnas_existentes(
        df,
        [
            "periodo",
            "tasa_actividad",
            "tasa_empleo",
            "tasa_desocupacion",
            "tasa_inactividad",
            "tasa_informalidad",
            "tasa_no_respuesta_ingresos_ocupados",
            "ingreso_promedio_ponderado_observado",
        ],
    )

    if columnas_resumen:
        st.dataframe(df[columnas_resumen], use_container_width=True)
    else:
        st.dataframe(df, use_container_width=True)

    with st.expander("Ver base histórica completa generada por el ETL"):
        st.dataframe(df, use_container_width=True)

    if "periodo" in df.columns:
        st.write("### Evolución rápida: actividad, empleo e inactividad")

        cols_linea = seleccionar_columnas_existentes(
            df,
            [
                "tasa_actividad",
                "tasa_empleo",
                "tasa_inactividad",
            ],
        )

        if cols_linea:
            st.line_chart(df.set_index("periodo")[cols_linea])

        with st.expander("Ver gráfico rápido con otros indicadores disponibles"):
            cols_linea_extra = seleccionar_columnas_existentes(
                df,
                [
                    "tasa_desocupacion",
                    "tasa_informalidad",
                    "tasa_no_respuesta_ingresos_ocupados",
                ],
            )

            if cols_linea_extra:
                st.line_chart(df.set_index("periodo")[cols_linea_extra])
            else:
                st.caption("No hay otros indicadores disponibles para graficar.")

    st.info(
        "Lectura recomendada: la desocupación debe interpretarse junto con actividad e "
        "inactividad. Una desocupación baja puede convivir con menor participación laboral."
    )


with tab2:
    st.header("EDA visual automático")

    st.info(
        "Estos gráficos son generados automáticamente por el pipeline de EDA a partir "
        "de la base histórica producida por el ETL."
    )

    graficos = [
        ("eda_01_univariado_indicadores_laborales.png", "Distribución de indicadores laborales"),
        ("eda_02_series_tiempo.png", "Evolución trimestral de indicadores"),
        ("eda_03_poblacion_expandida.png", "Composición de población expandida"),
        ("eda_04_ingresos_nominales.png", "Evolución de ingresos nominales"),
        ("eda_05_no_respuesta_ingresos.png", "No respuesta de ingresos"),
        ("eda_06_correlacion.png", "Matriz de correlación exploratoria"),
        ("eda_07_bivariado.png", "Análisis bivariado"),
        ("eda_08_multivariado_normalizado.png", "Comparativa normalizada"),
        ("eda_09_interanual.png", "Comparación interanual"),
    ]

    for archivo, titulo in graficos:
        st.subheader(titulo)
        mostrar_imagen(Path("graficos_eda") / archivo, titulo)

    st.warning(
        "La matriz de correlación y los gráficos bivariados son exploratorios. "
        "No deben interpretarse como relaciones causales."
    )


with tab3:
    st.header("Calidad de datos")

    calidad = leer_csv_seguro(ruta_calidad)
    outliers = leer_csv_seguro(ruta_outliers)

    if calidad is not None:
        st.write("### Reporte de calidad")
        st.dataframe(calidad, use_container_width=True)

    if outliers is not None:
        st.write("### Reporte de outliers por IQR")
        st.dataframe(outliers, use_container_width=True)

    st.info(
        "Los outliers se detectan de forma exploratoria. No se eliminan automáticamente. "
        "Los nulos en informalidad se conservan como no disponibles para no inventar datos."
    )


with tab4:
    st.header("Validaciones de coherencia")

    validaciones = leer_csv_seguro(ruta_validaciones)

    if validaciones is not None:
        st.dataframe(validaciones, use_container_width=True)
    else:
        st.warning("No se encontró reporte de validaciones.")

    st.info(
        "Actividad e inactividad se usan como control lógico. "
        "Las columnas operativas en cero no deben interpretarse como resultado real "
        "sin validar la fuente interna de la DGEyC."
    )


with tab5:
    st.header("Resumen de hallazgos")

    if ruta_resumen.exists():
        st.text(ruta_resumen.read_text(encoding="utf-8"))
    else:
        st.warning("No se encontró resumen de hallazgos.")

    st.warning(
        "Los ingresos se muestran en términos nominales. "
        "Para analizar poder adquisitivo real se requiere deflactar."
    )


with tab6:
    st.header("Indicadores operativos futuros")

    st.write(
        "El tablero actual trabaja con indicadores laborales y calidad de datos "
        "del aglomerado 18. Para medir desempeño de encuestadores se necesita una "
        "base interna de la DGEyC."
    )

    indicadores_operativos = pd.DataFrame({
        "Indicador propuesto": [
            "Encuestas asignadas",
            "Encuestas realizadas",
            "Tasa de efectividad",
            "Tasa de rechazo/no respuesta",
            "Tiempo promedio de cierre",
            "Tasa de correcciones/supervisión",
        ],
        "Qué mide": [
            "Carga de trabajo por encuestador",
            "Producción efectiva",
            "Realizadas sobre asignadas",
            "Dificultad para concretar entrevistas",
            "Velocidad del proceso",
            "Calidad de carga",
        ],
        "Dato interno necesario": [
            "id_encuestador, id_hogar, fecha_asignacion",
            "id_encuestador, estado_entrevista",
            "encuestas_asignadas, encuestas_realizadas",
            "estado_entrevista, motivo_no_respuesta",
            "fecha_inicio, fecha_cierre",
            "supervisada, requiere_correccion, errores_detectados",
        ],
    })

    st.dataframe(indicadores_operativos, use_container_width=True)

    st.success(
        "Esta pestaña deja planteada la ampliación institucional del sistema: "
        "integrar datos internos para medir desempeño operativo del relevamiento."
    )


with tab7:
    st.header("Descargar archivos generados")

    col1, col2, col3 = st.columns(3)

    with col1:
        descargar_archivo(ruta_historico, "Descargar histórico")
        descargar_archivo(ruta_indicadores, "Descargar indicadores dashboard")

    with col2:
        descargar_archivo(ruta_calidad, "Descargar calidad")
        descargar_archivo(ruta_outliers, "Descargar outliers")

    with col3:
        descargar_archivo(ruta_validaciones, "Descargar validaciones")
        descargar_archivo(ruta_resumen, "Descargar hallazgos")

    st.write("### Gráficos EDA")

    for archivo in sorted(Path("graficos_eda").glob("*.png")):
        descargar_archivo(archivo, f"Descargar {archivo.name}")
