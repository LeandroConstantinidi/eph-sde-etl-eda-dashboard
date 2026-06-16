"""
Pipeline integrado ETL + EDA — EPH Aglomerado 18
Santiago del Estero - La Banda

Práctica Profesionalizante II — ITSE 2026

Este módulo realiza el flujo completo:

1. Descargar microdatos EPH desde INDEC.
2. Extraer archivos ZIP.
3. Filtrar AGLOMERADO = 18.
4. Calcular indicadores laborales.
5. Actualizar historico_SDE.csv.
6. Validar calidad de datos.
7. Generar gráficos EDA.
8. Generar reportes.
9. Dejar resultados disponibles para Streamlit.

Uso por consola:

    python pipeline_etl_eda.py --todos
    python pipeline_etl_eda.py --anio 2025 --trimestre 4
    python pipeline_etl_eda.py --anio 2025
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import requests
from sklearn.preprocessing import MinMaxScaler


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

AGLOMERADO_SDE = 18
NOMBRE_AGLOMERADO = "Santiago del Estero - La Banda"

URL_BASE = "https://www.indec.gob.ar/ftp/cuadros/menusuperior/eph/"

ANIOS_DISPONIBLES = [2023, 2024, 2025]
TRIMESTRES = [1, 2, 3, 4]

DIRECTORIO_DATOS = Path("datos_eph")
DIRECTORIO_RESULTADOS = Path("resultados_eph")
DIRECTORIO_GRAFICOS = Path("graficos_eda")
DIRECTORIO_LOGS = Path("logs")

COLUMNAS_MONTO = [
    "ingreso_promedio_observado",
    "ingreso_mediano_observado",
    "ingreso_promedio_ponderado_observado",
]

COLUMNAS_ANTIGUAS_DESCARTAR = [
    "n_personas",
    "n_hogares",
    "pob_representada",
    "tasa_nr_ingresos",
    "ingreso_promedio",
    "ingreso_mediano",
]

COLUMNAS_OPERATIVAS_NO_INTERPRETAR = [
    "hogares_no_respuesta",
    "tasa_no_respuesta_hogar",
    "tasa_nr_hogar",
]

COLS_ML = [
    "tasa_actividad",
    "tasa_empleo",
    "tasa_desocupacion",
    "tasa_informalidad",
    "tasa_inactividad",
    "tasa_no_respuesta_ingresos_ocupados",
]

COLS_ING = [
    "ingreso_promedio_observado",
    "ingreso_mediano_observado",
    "ingreso_promedio_ponderado_observado",
]

COLS_POB = [
    "poblacion_expandida_total",
    "poblacion_expandida_mayores_10",
    "pea_expandida",
    "ocupados_expandidos",
    "desocupados_expandidos",
    "inactivos_expandidos",
]

COLS_MUESTRA = [
    "n_personas_muestra",
    "n_hogares_muestra",
]

AZUL = "#1A4480"
TEAL = "#0A5C40"
NARANJA = "#C47A00"
ROJO = "#922B21"
GRIS = "#6B7585"
VIOLETA = "#5B2C8C"


# ============================================================
# DATACLASS DE RESULTADOS
# ============================================================

@dataclass
class ResultadoPipeline:
    """Representa las rutas principales generadas por el pipeline."""

    historico: Path
    indicadores_base: Path
    reporte_calidad: Path
    reporte_outliers: Path
    reporte_validaciones: Path
    resumen_hallazgos: Path
    graficos: list[Path]


# ============================================================
# LOGGING
# ============================================================

def configurar_logging() -> None:
    """Configura carpeta y archivo de logs."""
    DIRECTORIO_LOGS.mkdir(exist_ok=True)

    logging.basicConfig(
        filename=DIRECTORIO_LOGS / "pipeline_etl_eda.log",
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        encoding="utf-8",
    )


# ============================================================
# UTILIDADES GENERALES
# ============================================================

def crear_directorios() -> None:
    """Crea los directorios del proyecto si no existen."""
    for directorio in [
        DIRECTORIO_DATOS,
        DIRECTORIO_RESULTADOS,
        DIRECTORIO_GRAFICOS,
        DIRECTORIO_LOGS,
    ]:
        directorio.mkdir(exist_ok=True)


def etiqueta_variable(columna: str) -> str:
    """Convierte nombres técnicos de columnas a etiquetas legibles."""
    return (
        columna.replace("tasa_", "")
        .replace("_observado", "")
        .replace("_ponderado", " ponderado")
        .replace("_ocupados", " ocupados")
        .replace("_", " ")
        .title()
    )


def formatear_eje_y(ax: plt.Axes, columna: str) -> None:
    """Formatea el eje Y como moneda o porcentaje según la variable."""
    if columna in COLUMNAS_MONTO:
        ax.yaxis.set_major_formatter(
            mtick.FuncFormatter(lambda valor, _: f"${valor / 1000:.0f}k")
        )
    else:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))


def guardar_figura(fig: plt.Figure, ruta: Path) -> None:
    """Guarda una figura en disco."""
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight", dpi=130)
    plt.close(fig)


# ============================================================
# ETL — EXTRACCIÓN
# ============================================================

def construir_url(anio: int, trimestre: int) -> tuple[str, str]:
    """Construye la URL esperada del ZIP de microdatos EPH."""
    nombre = f"EPH_usu_{trimestre}_Trim_{anio}_txt.zip"
    return URL_BASE + nombre, nombre


def descargar_zip(anio: int, trimestre: int, forzar: bool = False) -> Path | None:
    """Descarga el archivo ZIP oficial de EPH para un año y trimestre."""
    url, nombre_zip = construir_url(anio, trimestre)
    ruta_zip = DIRECTORIO_DATOS / nombre_zip

    if ruta_zip.exists() and not forzar:
        logging.info("ZIP ya existente, se omite descarga: %s", ruta_zip)
        return ruta_zip

    logging.info("Descargando ZIP: %s", url)

    try:
        respuesta = requests.get(url, timeout=60, stream=True)

        if respuesta.status_code != 200:
            logging.warning(
                "No se pudo descargar %s. HTTP %s",
                url,
                respuesta.status_code,
            )
            return None

        with open(ruta_zip, "wb") as archivo:
            for bloque in respuesta.iter_content(chunk_size=8192):
                if bloque:
                    archivo.write(bloque)

        logging.info("ZIP descargado correctamente: %s", ruta_zip)
        return ruta_zip

    except requests.RequestException as error:
        logging.exception("Error descargando ZIP %s: %s", url, error)
        return None


def extraer_zip(ruta_zip: Path, anio: int, trimestre: int) -> tuple[Path | None, Path | None]:
    """Extrae el ZIP y devuelve las rutas de base individual y hogar."""
    carpeta = DIRECTORIO_DATOS / f"{anio}T{trimestre}"
    carpeta.mkdir(exist_ok=True)

    try:
        with zipfile.ZipFile(ruta_zip, "r") as zip_ref:
            zip_ref.extractall(carpeta)
    except zipfile.BadZipFile:
        logging.exception("Archivo ZIP inválido: %s", ruta_zip)
        return None, None

    archivo_individual = None
    archivo_hogar = None

    for root, _, files in os.walk(carpeta):
        for file in files:
            nombre = file.lower()
            ruta = Path(root) / file

            if nombre.endswith(".txt") and "individual" in nombre:
                archivo_individual = ruta

            if nombre.endswith(".txt") and "hogar" in nombre:
                archivo_hogar = ruta

    if archivo_individual is None or archivo_hogar is None:
        logging.warning(
            "No se encontraron archivos individual/hogar en %s",
            carpeta,
        )

    return archivo_individual, archivo_hogar


# ============================================================
# ETL — TRANSFORMACIÓN
# ============================================================

def leer_txt_eph(ruta: Path) -> pd.DataFrame:
    """Lee un archivo TXT de EPH tolerando separadores y codificaciones."""
    intentos = [
        {"sep": ";", "encoding": "latin1"},
        {"sep": ";", "encoding": "utf-8"},
        {"sep": ",", "encoding": "latin1"},
        {"sep": ",", "encoding": "utf-8"},
    ]

    for params in intentos:
        try:
            df = pd.read_csv(ruta, low_memory=False, **params)
            if df.shape[1] > 1:
                df.columns = [str(c).strip().upper() for c in df.columns]
                return df
        except Exception:
            continue

    raise ValueError(f"No se pudo leer el archivo: {ruta}")


def cargar_y_filtrar(
    ruta_individual: Path,
    ruta_hogar: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga las bases de EPH y filtra AGLOMERADO = 18."""
    individual = leer_txt_eph(ruta_individual)
    hogar = leer_txt_eph(ruta_hogar)

    if "AGLOMERADO" not in individual.columns:
        raise KeyError("La base individual no tiene columna AGLOMERADO.")

    if "AGLOMERADO" not in hogar.columns:
        raise KeyError("La base hogar no tiene columna AGLOMERADO.")

    individual["AGLOMERADO"] = pd.to_numeric(
        individual["AGLOMERADO"],
        errors="coerce",
    )
    hogar["AGLOMERADO"] = pd.to_numeric(
        hogar["AGLOMERADO"],
        errors="coerce",
    )

    individual_sde = individual[individual["AGLOMERADO"] == AGLOMERADO_SDE].copy()
    hogar_sde = hogar[hogar["AGLOMERADO"] == AGLOMERADO_SDE].copy()

    return individual_sde.reset_index(drop=True), hogar_sde.reset_index(drop=True)


def preparar_variables_individuales(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte a numéricas las variables individuales usadas en indicadores."""
    df = df.copy()

    columnas = [
        "ESTADO",
        "PONDERA",
        "CH04",
        "CH06",
        "P21",
        "EMPLEO",
    ]

    for col in columnas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def promedio_ponderado(valores: pd.Series, ponderadores: pd.Series) -> float | None:
    """Calcula promedio ponderado ignorando valores no válidos."""
    mascara = valores.notna() & ponderadores.notna() & (ponderadores > 0)

    if mascara.sum() == 0:
        return None

    return float(np.average(valores[mascara], weights=ponderadores[mascara]))


def calcular_indicadores(
    individual_sde: pd.DataFrame,
    hogar_sde: pd.DataFrame,
    anio: int,
    trimestre: int,
) -> dict[str, Any]:
    """Calcula indicadores laborales ponderados del aglomerado 18."""
    df = preparar_variables_individuales(individual_sde)

    requeridas = ["ESTADO", "PONDERA"]

    for col in requeridas:
        if col not in df.columns:
            raise KeyError(f"Falta columna obligatoria: {col}")

    mayores_10 = df[df["ESTADO"].isin([1, 2, 3])]
    pea = df[df["ESTADO"].isin([1, 2])]
    ocupados = df[df["ESTADO"] == 1]
    desocupados = df[df["ESTADO"] == 2]
    inactivos = df[df["ESTADO"] == 3]

    total_mayores_10 = mayores_10["PONDERA"].sum()
    total_pea = pea["PONDERA"].sum()
    total_ocupados = ocupados["PONDERA"].sum()
    total_desocupados = desocupados["PONDERA"].sum()
    total_inactivos = inactivos["PONDERA"].sum()
    total_poblacion = df["PONDERA"].sum()

    tasa_actividad = (
        total_pea / total_mayores_10 * 100
        if total_mayores_10 > 0
        else np.nan
    )
    tasa_empleo = (
        total_ocupados / total_mayores_10 * 100
        if total_mayores_10 > 0
        else np.nan
    )
    tasa_desocupacion = (
        total_desocupados / total_pea * 100
        if total_pea > 0
        else np.nan
    )
    tasa_inactividad = (
        total_inactivos / total_mayores_10 * 100
        if total_mayores_10 > 0
        else np.nan
    )

    tasa_informalidad = np.nan

    if "EMPLEO" in df.columns:
        ocupados_empleo = ocupados[ocupados["EMPLEO"].isin([1, 2])]
        total_ocupados_empleo = ocupados_empleo["PONDERA"].sum()

        if total_ocupados_empleo > 0:
            informales = ocupados_empleo[ocupados_empleo["EMPLEO"] == 2]
            tasa_informalidad = (
                informales["PONDERA"].sum() / total_ocupados_empleo * 100
            )

    tasa_no_respuesta_ingresos = np.nan
    n_sin_respuesta = np.nan
    n_con_ingreso_valido = np.nan
    ingreso_promedio = np.nan
    ingreso_mediano = np.nan
    ingreso_promedio_ponderado = np.nan

    if "P21" in ocupados.columns:
        ingresos = pd.to_numeric(ocupados["P21"], errors="coerce")

        # En la EPH los valores positivos son ingresos declarados válidos.
        ingresos_validos = ingresos[ingresos > 0]

        sin_respuesta = ingresos.eq(-9)
        n_sin_respuesta = int(sin_respuesta.sum())
        n_con_ingreso_valido = int(ingresos_validos.shape[0])

        if len(ocupados) > 0:
            tasa_no_respuesta_ingresos = n_sin_respuesta / len(ocupados) * 100

        if not ingresos_validos.empty:
            ingreso_promedio = float(ingresos_validos.mean())
            ingreso_mediano = float(ingresos_validos.median())

            ingreso_promedio_ponderado = promedio_ponderado(
                ingresos.where(ingresos > 0),
                ocupados["PONDERA"],
            )

    return {
        "anio": int(anio),
        "trimestre": int(trimestre),
        "periodo": f"{anio}T{trimestre}",
        "aglomerado": AGLOMERADO_SDE,
        "nombre_aglomerado": NOMBRE_AGLOMERADO,
        "n_personas_muestra": int(len(df)),
        "n_hogares_muestra": int(len(hogar_sde)),
        "poblacion_expandida_total": round(total_poblacion, 0),
        "poblacion_expandida_mayores_10": round(total_mayores_10, 0),
        "pea_expandida": round(total_pea, 0),
        "ocupados_expandidos": round(total_ocupados, 0),
        "desocupados_expandidos": round(total_desocupados, 0),
        "inactivos_expandidos": round(total_inactivos, 0),
        "tasa_actividad": round(tasa_actividad, 2),
        "tasa_empleo": round(tasa_empleo, 2),
        "tasa_desocupacion": round(tasa_desocupacion, 2),
        "tasa_inactividad": round(tasa_inactividad, 2),
        "tasa_informalidad": round(tasa_informalidad, 2)
        if pd.notna(tasa_informalidad)
        else np.nan,
        "tasa_no_respuesta_ingresos_ocupados": round(
            tasa_no_respuesta_ingresos,
            2,
        )
        if pd.notna(tasa_no_respuesta_ingresos)
        else np.nan,
        "n_ocupados_sin_respuesta_ingreso": n_sin_respuesta,
        "n_ocupados_con_ingreso_valido": n_con_ingreso_valido,
        "ingreso_promedio_observado": round(ingreso_promedio, 0)
        if pd.notna(ingreso_promedio)
        else np.nan,
        "ingreso_mediano_observado": round(ingreso_mediano, 0)
        if pd.notna(ingreso_mediano)
        else np.nan,
        "ingreso_promedio_ponderado_observado": round(
            ingreso_promedio_ponderado,
            0,
        )
        if ingreso_promedio_ponderado is not None
        else np.nan,
        "observacion_metodologica": (
            "Indicadores calculados para AGLOMERADO 18. "
            "Ingresos expresados en términos nominales."
        ),
    }


# ============================================================
# ETL — CARGA
# ============================================================

def guardar_indicadores(indicadores: dict[str, Any]) -> Path:
    """Guarda indicadores del período y actualiza historico_SDE.csv."""
    df_nuevo = pd.DataFrame([indicadores])
    periodo = indicadores["periodo"]

    ruta_periodo = DIRECTORIO_RESULTADOS / f"indicadores_SDE_{periodo}.csv"
    ruta_historico = DIRECTORIO_RESULTADOS / "historico_SDE.csv"

    df_nuevo.to_csv(ruta_periodo, index=False, encoding="utf-8-sig")

    if ruta_historico.exists():
        historico = pd.read_csv(ruta_historico)
        historico = historico[historico["periodo"] != periodo]
        historico = pd.concat([historico, df_nuevo], ignore_index=True)
    else:
        historico = df_nuevo

    historico["anio"] = pd.to_numeric(historico["anio"], errors="coerce")
    historico["trimestre"] = pd.to_numeric(
        historico["trimestre"],
        errors="coerce",
    )

    historico = (
        historico.sort_values(["anio", "trimestre"])
        .reset_index(drop=True)
    )

    historico.to_csv(ruta_historico, index=False, encoding="utf-8-sig")

    # Copia de conveniencia en raíz del proyecto para Colab/Streamlit
    historico.to_csv("historico_SDE.csv", index=False, encoding="utf-8-sig")

    return ruta_historico


def procesar_trimestre(
    anio: int,
    trimestre: int,
    forzar_descarga: bool = False,
) -> dict[str, Any] | None:
    """Ejecuta el ETL de un trimestre."""
    logging.info("Procesando trimestre %sT%s", anio, trimestre)

    ruta_zip = descargar_zip(anio, trimestre, forzar=forzar_descarga)

    if ruta_zip is None:
        logging.warning("No se procesa %sT%s porque no se descargó ZIP.", anio, trimestre)
        return None

    ruta_individual, ruta_hogar = extraer_zip(ruta_zip, anio, trimestre)

    if ruta_individual is None or ruta_hogar is None:
        logging.warning("No se procesa %sT%s porque faltan archivos TXT.", anio, trimestre)
        return None

    individual_sde, hogar_sde = cargar_y_filtrar(ruta_individual, ruta_hogar)

    if individual_sde.empty:
        logging.warning("Base individual vacía para aglomerado 18 en %sT%s", anio, trimestre)
        return None

    indicadores = calcular_indicadores(
        individual_sde,
        hogar_sde,
        anio,
        trimestre,
    )

    guardar_indicadores(indicadores)

    logging.info("Trimestre procesado correctamente: %sT%s", anio, trimestre)

    return indicadores


def ejecutar_etl_todos(
    anios: list[int] | None = None,
    forzar_descarga: bool = False,
) -> list[dict[str, Any]]:
    """Procesa todos los años y trimestres configurados."""
    anios = anios or ANIOS_DISPONIBLES
    resultados = []

    for anio in anios:
        for trimestre in TRIMESTRES:
            resultado = procesar_trimestre(
                anio,
                trimestre,
                forzar_descarga=forzar_descarga,
            )

            if resultado is not None:
                resultados.append(resultado)

    return resultados


# ============================================================
# EDA — PROCESAMIENTO Y VALIDACIONES
# ============================================================

def cargar_historico() -> pd.DataFrame:
    """Carga historico_SDE.csv desde resultados o desde raíz."""
    ruta_resultados = DIRECTORIO_RESULTADOS / "historico_SDE.csv"
    ruta_raiz = Path("historico_SDE.csv")

    if ruta_resultados.exists():
        ruta = ruta_resultados
    elif ruta_raiz.exists():
        ruta = ruta_raiz
    else:
        raise FileNotFoundError("No se encontró historico_SDE.csv.")

    df = pd.read_csv(ruta)
    df.columns = [
        str(col).strip().lower().replace(" ", "_")
        for col in df.columns
    ]

    return df


def preparar_historico_para_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia y ordena la base histórica para el EDA."""
    df = df.copy()

    columnas_descartar = [
        col for col in COLUMNAS_ANTIGUAS_DESCARTAR
        if col in df.columns
    ]

    if columnas_descartar:
        df = df.drop(columns=columnas_descartar)

    columnas_numericas = (
        COLS_ML
        + COLS_ING
        + COLS_POB
        + COLS_MUESTRA
        + [
            "anio",
            "trimestre",
            "aglomerado",
            "n_ocupados_sin_respuesta_ingreso",
            "n_ocupados_con_ingreso_valido",
        ]
        + COLUMNAS_OPERATIVAS_NO_INTERPRETAR
    )

    for col in columnas_numericas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if {"anio", "trimestre"}.issubset(df.columns):
        df = df.sort_values(["anio", "trimestre"]).reset_index(drop=True)

    return df


def generar_reporte_calidad(df: pd.DataFrame) -> pd.DataFrame:
    """Genera reporte de calidad de datos."""
    return pd.DataFrame({
        "columna": df.columns,
        "tipo": [str(df[col].dtype) for col in df.columns],
        "nulos": [int(df[col].isna().sum()) for col in df.columns],
        "porcentaje_nulos": [
            round(float(df[col].isna().mean() * 100), 2)
            for col in df.columns
        ],
        "valores_unicos": [
            int(df[col].nunique(dropna=True))
            for col in df.columns
        ],
    }).sort_values("porcentaje_nulos", ascending=False)


def generar_reporte_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Detecta outliers por IQR en indicadores laborales e ingresos."""
    filas = []

    for col in [c for c in (COLS_ML + COLS_ING) if c in df.columns]:
        serie = pd.to_numeric(df[col], errors="coerce").dropna()

        if serie.empty:
            continue

        q1 = serie.quantile(0.25)
        q3 = serie.quantile(0.75)
        iqr = q3 - q1
        limite_inferior = q1 - 1.5 * iqr
        limite_superior = q3 + 1.5 * iqr
        outliers = ((serie < limite_inferior) | (serie > limite_superior)).sum()

        filas.append({
            "columna": col,
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "limite_inferior": round(limite_inferior, 2),
            "limite_superior": round(limite_superior, 2),
            "outliers_iqr": int(outliers),
            "criterio": "IQR exploratorio; no se eliminan automáticamente.",
        })

    return pd.DataFrame(filas)


def generar_validaciones_coherencia(df: pd.DataFrame) -> pd.DataFrame:
    """Genera validaciones de coherencia interna."""
    validaciones = []

    if {"tasa_actividad", "tasa_inactividad"}.issubset(df.columns):
        df["actividad_mas_inactividad"] = (
            df["tasa_actividad"] + df["tasa_inactividad"]
        )
        max_diferencia = float(
            (df["actividad_mas_inactividad"] - 100).abs().max()
        )

        validaciones.append({
            "validacion": "tasa_actividad + tasa_inactividad",
            "resultado": round(max_diferencia, 4),
            "interpretacion": (
                "Debe aproximarse a 100. Es control lógico, no hallazgo causal."
            ),
        })

    if "aglomerado" in df.columns:
        aglos = df["aglomerado"].dropna().unique().tolist()

        validaciones.append({
            "validacion": "aglomerado",
            "resultado": str(aglos),
            "interpretacion": "Para este proyecto debería ser solo 18.",
        })

    for col in COLUMNAS_OPERATIVAS_NO_INTERPRETAR:
        if col in df.columns:
            todo_cero = bool(df[col].fillna(0).eq(0).all())

            validaciones.append({
                "validacion": col,
                "resultado": "todos cero" if todo_cero else "con valores",
                "interpretacion": (
                    "No interpretar como indicador real sin validar fuente interna DGEyC."
                ),
            })

    if "tasa_informalidad" in df.columns:
        n_nulos = int(df["tasa_informalidad"].isna().sum())

        validaciones.append({
            "validacion": "nulos_tasa_informalidad",
            "resultado": n_nulos,
            "interpretacion": (
                "No se imputan. Se conservan como no disponibles."
            ),
        })

    return pd.DataFrame(validaciones)


# ============================================================
# EDA — GRÁFICOS
# ============================================================

def limpiar_graficos_previos() -> None:
    """Elimina gráficos anteriores para regenerarlos."""
    DIRECTORIO_GRAFICOS.mkdir(exist_ok=True)

    for archivo in DIRECTORIO_GRAFICOS.glob("*"):
        if archivo.is_file():
            archivo.unlink()


def grafico_univariado(df: pd.DataFrame) -> Path | None:
    """Genera histogramas de indicadores laborales."""
    columnas = [c for c in COLS_ML if c in df.columns]

    if not columnas:
        return None

    n_cols = 3
    n_rows = int(np.ceil(len(columnas) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
    axes = np.array(axes).reshape(-1)

    fig.suptitle(
        "Distribución de indicadores laborales\n"
        "Aglomerado 18 — Santiago del Estero - La Banda",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    colores = [AZUL, TEAL, ROJO, NARANJA, VIOLETA, GRIS]

    for ax, col, color in zip(axes, columnas, colores):
        data = df[col].dropna()

        if data.empty:
            ax.set_visible(False)
            continue

        bins = min(6, max(3, len(data)))

        ax.hist(
            data,
            bins=bins,
            color=color,
            alpha=0.75,
            edgecolor="white",
        )

        ax.axvline(
            data.mean(),
            color=color,
            linestyle="--",
            linewidth=1.5,
            label=f"Media: {data.mean():.1f}",
        )

        ax.axvline(
            data.median(),
            color="black",
            linestyle=":",
            linewidth=1.5,
            label=f"Mediana: {data.median():.1f}",
        )

        ax.set_title(etiqueta_variable(col), fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)

    for ax in axes[len(columnas):]:
        ax.set_visible(False)

    ruta = DIRECTORIO_GRAFICOS / "eda_01_univariado_indicadores_laborales.png"
    guardar_figura(fig, ruta)

    return ruta


def grafico_series_tiempo(df: pd.DataFrame) -> Path | None:
    """Genera evolución trimestral de indicadores."""
    if "periodo" not in df.columns or len(df) < 2:
        return None

    x = list(range(len(df)))
    periodos = df["periodo"].astype(str)

    configs = [
        ("tasa_actividad", "tasa_empleo", "Actividad y empleo (%)", AZUL, TEAL),
        ("tasa_desocupacion", None, "Desocupación (%)", ROJO, None),
        ("tasa_informalidad", None, "Informalidad laboral (%)", NARANJA, None),
        ("tasa_inactividad", None, "Inactividad (%)", VIOLETA, None),
        ("tasa_no_respuesta_ingresos_ocupados", None, "No respuesta ingresos (%)", GRIS, None),
        ("ingreso_promedio_ponderado_observado", "ingreso_mediano_observado", "Ingresos nominales ($)", AZUL, TEAL),
    ]

    configs = [c for c in configs if c[0] in df.columns]

    if not configs:
        return None

    n_cols = 3
    n_rows = int(np.ceil(len(configs) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4.8 * n_rows))
    axes = np.array(axes).reshape(-1)

    fig.suptitle(
        "Evolución trimestral de indicadores\n"
        "Aglomerado 18 — Santiago del Estero - La Banda",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    for ax, (col1, col2, titulo, c1, c2) in zip(axes, configs):
        ax.plot(
            x,
            df[col1],
            color=c1,
            linewidth=2.2,
            marker="o",
            markersize=5,
            label=etiqueta_variable(col1),
        )

        if col2 and col2 in df.columns:
            ax.plot(
                x,
                df[col2],
                color=c2,
                linewidth=2.2,
                marker="s",
                markersize=5,
                linestyle="--",
                label=etiqueta_variable(col2),
            )

        ax.set_title(titulo, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(periodos, rotation=45, ha="right", fontsize=8)
        formatear_eje_y(ax, col1)
        ax.legend(fontsize=8)

        if df[col1].notna().sum() > 0:
            ax.axhline(
                df[col1].mean(),
                color=c1,
                linestyle=":",
                alpha=0.35,
                linewidth=1,
            )

    for ax in axes[len(configs):]:
        ax.set_visible(False)

    ruta = DIRECTORIO_GRAFICOS / "eda_02_series_tiempo.png"
    guardar_figura(fig, ruta)

    return ruta


def grafico_poblacion_expandida(df: pd.DataFrame) -> Path | None:
    """Genera gráfico de población expandida."""
    columnas = [
        "ocupados_expandidos",
        "desocupados_expandidos",
        "inactivos_expandidos",
    ]

    if "periodo" not in df.columns or len(df) < 2:
        return None

    if not all(col in df.columns for col in columnas):
        return None

    x = list(range(len(df)))
    periodos = df["periodo"].astype(str)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    fig.suptitle(
        "Composición de población expandida",
        fontsize=12,
        fontweight="bold",
    )

    ax = axes[0]

    ax.stackplot(
        x,
        df["ocupados_expandidos"],
        df["desocupados_expandidos"],
        df["inactivos_expandidos"],
        labels=["Ocupados", "Desocupados", "Inactivos"],
        colors=[TEAL, ROJO, GRIS],
        alpha=0.8,
    )

    ax.set_title("Composición: ocupados, desocupados e inactivos")
    ax.set_xticks(x)
    ax.set_xticklabels(periodos, rotation=45, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(
        mtick.FuncFormatter(lambda valor, _: f"{valor / 1000:.0f}k")
    )
    ax.legend(fontsize=9)

    ax2 = axes[1]

    if {"tasa_actividad", "tasa_inactividad"}.issubset(df.columns):
        ax2.plot(
            x,
            df["tasa_actividad"],
            color=AZUL,
            linewidth=2.2,
            marker="o",
            label="Actividad",
        )

        ax2.plot(
            x,
            df["tasa_inactividad"],
            color=VIOLETA,
            linewidth=2.2,
            marker="s",
            linestyle="--",
            label="Inactividad",
        )

        ax2.set_title("Actividad vs inactividad (%)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(periodos, rotation=45, ha="right", fontsize=8)
        ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
        ax2.legend(fontsize=9)

    ruta = DIRECTORIO_GRAFICOS / "eda_03_poblacion_expandida.png"
    guardar_figura(fig, ruta)

    return ruta


def grafico_ingresos(df: pd.DataFrame) -> Path | None:
    """Genera gráfico de ingresos nominales."""
    if "periodo" not in df.columns or len(df) < 2:
        return None

    if not any(col in df.columns for col in COLS_ING):
        return None

    x = list(range(len(df)))
    periodos = df["periodo"].astype(str)

    fig, ax = plt.subplots(figsize=(12, 5))

    if "ingreso_promedio_ponderado_observado" in df.columns:
        ax.plot(
            x,
            df["ingreso_promedio_ponderado_observado"],
            color=TEAL,
            linewidth=2.2,
            marker="o",
            label="Promedio ponderado",
        )

    if "ingreso_promedio_observado" in df.columns:
        ax.plot(
            x,
            df["ingreso_promedio_observado"],
            color=NARANJA,
            linewidth=1.8,
            marker="^",
            linestyle="--",
            label="Promedio simple",
        )

    if "ingreso_mediano_observado" in df.columns:
        ax.plot(
            x,
            df["ingreso_mediano_observado"],
            color=AZUL,
            linewidth=1.8,
            marker="s",
            linestyle=":",
            label="Mediana",
        )

    ax.set_title(
        "Evolución de ingresos observados nominales",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(periodos, rotation=45, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(
        mtick.FuncFormatter(lambda valor, _: f"${valor / 1000:.0f}k")
    )
    ax.legend(fontsize=9)

    ruta = DIRECTORIO_GRAFICOS / "eda_04_ingresos_nominales.png"
    guardar_figura(fig, ruta)

    return ruta


def grafico_no_respuesta_ingresos(df: pd.DataFrame) -> Path | None:
    """Genera gráfico de tasa de no respuesta de ingresos."""
    col = "tasa_no_respuesta_ingresos_ocupados"

    if "periodo" not in df.columns or col not in df.columns or len(df) < 2:
        return None

    fig, ax = plt.subplots(figsize=(12, 4.5))

    ax.plot(
        df["periodo"],
        df[col],
        marker="o",
        linewidth=2.2,
        color=GRIS,
    )

    ax.set_title(
        "No respuesta de ingresos de ocupados",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_ylabel("Porcentaje")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.tick_params(axis="x", rotation=45)

    ruta = DIRECTORIO_GRAFICOS / "eda_05_no_respuesta_ingresos.png"
    guardar_figura(fig, ruta)

    return ruta


def grafico_correlacion(df: pd.DataFrame) -> Path | None:
    """Genera matriz de correlación exploratoria."""
    cols_corr = [
        "tasa_actividad",
        "tasa_empleo",
        "tasa_desocupacion",
        "tasa_inactividad",
        "tasa_no_respuesta_ingresos_ocupados",
        "ingreso_promedio_ponderado_observado",
    ]

    cols_corr = [col for col in cols_corr if col in df.columns]

    if len(cols_corr) < 2 or len(df) < 3:
        return None

    corr = df[cols_corr].corr().round(2)

    fig, ax = plt.subplots(figsize=(9, 7))

    imagen = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")

    ax.set_xticks(range(len(cols_corr)))
    ax.set_yticks(range(len(cols_corr)))

    etiquetas = [etiqueta_variable(col) for col in cols_corr]

    ax.set_xticklabels(etiquetas, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(etiquetas, fontsize=9)

    for i in range(len(cols_corr)):
        for j in range(len(cols_corr)):
            ax.text(
                j,
                i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
            )

    ax.set_title(
        "Matriz de correlación — análisis exploratorio",
        fontsize=12,
        fontweight="bold",
    )

    fig.colorbar(imagen, ax=ax, shrink=0.8)

    ruta = DIRECTORIO_GRAFICOS / "eda_06_correlacion.png"
    guardar_figura(fig, ruta)

    return ruta


def grafico_bivariado(df: pd.DataFrame) -> Path | None:
    """Genera gráficos bivariados."""
    pares = [
        ("tasa_actividad", "tasa_inactividad", "Actividad vs inactividad"),
        ("tasa_desocupacion", "tasa_no_respuesta_ingresos_ocupados", "Desocupación vs no respuesta ingresos"),
    ]

    pares_disponibles = [
        (x, y, titulo)
        for x, y, titulo in pares
        if x in df.columns and y in df.columns
    ]

    if not pares_disponibles or len(df) < 3:
        return None

    fig, axes = plt.subplots(
        1,
        len(pares_disponibles),
        figsize=(6 * len(pares_disponibles), 5),
    )

    if len(pares_disponibles) == 1:
        axes = [axes]

    for ax, (cx, cy, titulo) in zip(axes, pares_disponibles):
        ax.scatter(
            df[cx],
            df[cy],
            s=90,
            edgecolors="white",
            color=AZUL,
        )

        if "periodo" in df.columns:
            for _, row in df.iterrows():
                if pd.notna(row[cx]) and pd.notna(row[cy]):
                    ax.annotate(
                        str(row["periodo"]),
                        (row[cx], row[cy]),
                        textcoords="offset points",
                        xytext=(5, 4),
                        fontsize=8,
                    )

        validos = df[[cx, cy]].dropna()

        if len(validos) >= 2:
            z = np.polyfit(validos[cx], validos[cy], 1)
            xr = np.linspace(validos[cx].min(), validos[cx].max(), 100)

            ax.plot(
                xr,
                np.poly1d(z)(xr),
                "--",
                color=ROJO,
                alpha=0.6,
            )

            r = validos[[cx, cy]].corr().iloc[0, 1]

            ax.text(
                0.05,
                0.95,
                f"r = {r:.2f}",
                transform=ax.transAxes,
                va="top",
            )

        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.set_xlabel(etiqueta_variable(cx))
        ax.set_ylabel(etiqueta_variable(cy))

    ruta = DIRECTORIO_GRAFICOS / "eda_07_bivariado.png"
    guardar_figura(fig, ruta)

    return ruta


def grafico_normalizado(df: pd.DataFrame) -> Path | None:
    """Genera comparativa normalizada de indicadores."""
    cols_norm = [
        "tasa_actividad",
        "tasa_empleo",
        "tasa_desocupacion",
        "tasa_inactividad",
        "tasa_no_respuesta_ingresos_ocupados",
    ]

    cols_norm = [col for col in cols_norm if col in df.columns]

    if len(cols_norm) < 2 or len(df) < 2:
        return None

    scaler = MinMaxScaler()

    df_norm = pd.DataFrame(
        scaler.fit_transform(df[cols_norm]),
        columns=cols_norm,
        index=df.index,
    )

    x = list(range(len(df)))
    periodos = df["periodo"].astype(str) if "periodo" in df.columns else df.index.astype(str)

    fig, ax = plt.subplots(figsize=(13, 5))

    colores = [AZUL, TEAL, ROJO, VIOLETA, GRIS]

    for col, color in zip(cols_norm, colores):
        ax.plot(
            x,
            df_norm[col],
            linewidth=2,
            marker="o",
            markersize=4,
            color=color,
            label=etiqueta_variable(col),
        )

    ax.set_title(
        "Comparativa normalizada de indicadores (0=mínimo, 1=máximo)",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(periodos, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Valor normalizado")
    ax.legend(fontsize=9)

    ruta = DIRECTORIO_GRAFICOS / "eda_08_multivariado_normalizado.png"
    guardar_figura(fig, ruta)

    return ruta


def grafico_interanual(df: pd.DataFrame) -> Path | None:
    """Genera comparación interanual por trimestre."""
    if not {"anio", "trimestre"}.issubset(df.columns):
        return None

    if len(df["anio"].dropna().unique()) < 2:
        return None

    configs = [
        ("tasa_actividad", "Tasa de actividad (%)", AZUL),
        ("tasa_desocupacion", "Tasa de desocupación (%)", ROJO),
        ("tasa_inactividad", "Tasa de inactividad (%)", VIOLETA),
    ]

    configs = [config for config in configs if config[0] in df.columns]

    if not configs:
        return None

    fig, axes = plt.subplots(
        1,
        len(configs),
        figsize=(5 * len(configs), 5),
    )

    if len(configs) == 1:
        axes = [axes]

    fig.suptitle(
        "Comparación interanual — mismo trimestre",
        fontsize=12,
        fontweight="bold",
    )

    for ax, (col, titulo, color) in zip(axes, configs):
        data = df.groupby(["trimestre", "anio"])[col].first().unstack()

        for anio in data.columns:
            ax.plot(
                data.index,
                data[anio],
                marker="o",
                linewidth=2,
                markersize=6,
                label=str(int(anio)),
            )

        ax.set_title(titulo, fontsize=10, fontweight="bold")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels(["T1", "T2", "T3", "T4"])
        ax.set_xlabel("Trimestre")
        ax.legend(title="Año", fontsize=9)

    ruta = DIRECTORIO_GRAFICOS / "eda_09_interanual.png"
    guardar_figura(fig, ruta)

    return ruta


def generar_graficos_eda(df: pd.DataFrame) -> list[Path]:
    """Genera todos los gráficos EDA disponibles."""
    limpiar_graficos_previos()

    funciones = [
        grafico_univariado,
        grafico_series_tiempo,
        grafico_poblacion_expandida,
        grafico_ingresos,
        grafico_no_respuesta_ingresos,
        grafico_correlacion,
        grafico_bivariado,
        grafico_normalizado,
        grafico_interanual,
    ]

    rutas = []

    for funcion in funciones:
        ruta = funcion(df)

        if ruta is not None:
            rutas.append(ruta)

    return rutas


# ============================================================
# EDA — RESUMEN Y REPORTES
# ============================================================

def generar_resumen_hallazgos(df: pd.DataFrame) -> Path:
    """Genera resumen textual de hallazgos exploratorios."""
    ruta = DIRECTORIO_RESULTADOS / "resumen_hallazgos_eda.txt"

    lineas = [
        "Resumen de hallazgos del EDA",
        "=" * 60,
        "",
        "Unidad territorial: AGLOMERADO 18 — Santiago del Estero - La Banda.",
        "Los ingresos se interpretan como nominales.",
        "La correlación es exploratoria y no implica causalidad.",
        "",
    ]

    if len(df) >= 2:
        primer = df.iloc[0]
        ultimo = df.iloc[-1]

        comparacion = [
            ("tasa_actividad", "Tasa de actividad"),
            ("tasa_empleo", "Tasa de empleo"),
            ("tasa_desocupacion", "Tasa de desocupación"),
            ("tasa_inactividad", "Tasa de inactividad"),
            ("tasa_no_respuesta_ingresos_ocupados", "No respuesta de ingresos"),
            ("ingreso_promedio_ponderado_observado", "Ingreso promedio ponderado nominal"),
        ]

        lineas.append("Comparación entre primer y último período:")
        lineas.append("")

        for col, etiqueta in comparacion:
            if col not in df.columns:
                continue

            v_ini = primer[col]
            v_fin = ultimo[col]

            if pd.isna(v_ini) or pd.isna(v_fin):
                continue

            diff = v_fin - v_ini
            signo = "sube" if diff > 0 else "baja"

            if col in COLUMNAS_MONTO:
                lineas.append(
                    f"- {etiqueta}: ${v_ini:,.0f} → ${v_fin:,.0f} "
                    f"({signo} ${abs(diff):,.0f})."
                )
            else:
                lineas.append(
                    f"- {etiqueta}: {v_ini:.1f}% → {v_fin:.1f}% "
                    f"({signo} {abs(diff):.1f} puntos porcentuales)."
                )

    lineas.extend([
        "",
        "Advertencia metodológica:",
        "- Las columnas operativas de desempeño de encuestadores requieren una base interna de la DGEyC.",
        "- Los valores de no respuesta operativa de hogares no deben interpretarse como reales si aparecen todos en cero.",
        "- La informalidad no se imputa si aparece como no disponible en algunos períodos.",
    ])

    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write("\n".join(lineas))

    return ruta


def ejecutar_eda() -> ResultadoPipeline:
    """Ejecuta el pipeline de EDA sobre historico_SDE.csv."""
    logging.info("Ejecutando EDA automático.")

    df = cargar_historico()
    df_eda = preparar_historico_para_eda(df)

    ruta_historico = DIRECTORIO_RESULTADOS / "historico_SDE.csv"

    if not ruta_historico.exists():
        df_eda.to_csv(ruta_historico, index=False, encoding="utf-8-sig")

    reporte_calidad = generar_reporte_calidad(df_eda)
    reporte_outliers = generar_reporte_outliers(df_eda)
    reporte_validaciones = generar_validaciones_coherencia(df_eda)

    ruta_calidad = DIRECTORIO_RESULTADOS / "reporte_calidad_datos.csv"
    ruta_outliers = DIRECTORIO_RESULTADOS / "reporte_outliers_iqr.csv"
    ruta_validaciones = DIRECTORIO_RESULTADOS / "reporte_validaciones_coherencia.csv"
    ruta_indicadores_base = DIRECTORIO_RESULTADOS / "indicadores_para_dashboard.csv"

    reporte_calidad.to_csv(ruta_calidad, index=False, encoding="utf-8-sig")
    reporte_outliers.to_csv(ruta_outliers, index=False, encoding="utf-8-sig")
    reporte_validaciones.to_csv(ruta_validaciones, index=False, encoding="utf-8-sig")
    df_eda.to_csv(ruta_indicadores_base, index=False, encoding="utf-8-sig")

    graficos = generar_graficos_eda(df_eda)
    ruta_resumen = generar_resumen_hallazgos(df_eda)

    logging.info("EDA automático finalizado.")

    return ResultadoPipeline(
        historico=ruta_historico,
        indicadores_base=ruta_indicadores_base,
        reporte_calidad=ruta_calidad,
        reporte_outliers=ruta_outliers,
        reporte_validaciones=ruta_validaciones,
        resumen_hallazgos=ruta_resumen,
        graficos=graficos,
    )


# ============================================================
# PIPELINE COMPLETO ETL + EDA
# ============================================================

def ejecutar_pipeline_completo(
    todos: bool = False,
    anio: int | None = None,
    trimestre: int | None = None,
    forzar_descarga: bool = False,
) -> ResultadoPipeline:
    """Ejecuta ETL y luego EDA."""
    crear_directorios()
    configurar_logging()

    logging.info("Iniciando pipeline completo ETL + EDA.")

    if todos:
        ejecutar_etl_todos(forzar_descarga=forzar_descarga)

    elif anio is not None and trimestre is not None:
        procesar_trimestre(anio, trimestre, forzar_descarga=forzar_descarga)

    elif anio is not None:
        for tri in TRIMESTRES:
            procesar_trimestre(anio, tri, forzar_descarga=forzar_descarga)

    else:
        logging.info("No se ejecutó ETL. Se intentará ejecutar EDA con historico existente.")

    resultado = ejecutar_eda()

    logging.info("Pipeline completo finalizado.")

    return resultado


# ============================================================
# CLI
# ============================================================

def main() -> None:
    """Entrada por consola."""
    parser = argparse.ArgumentParser(
        description="Pipeline integrado ETL + EDA para EPH Aglomerado 18."
    )

    parser.add_argument("--todos", action="store_true", help="Procesa todos los períodos configurados.")
    parser.add_argument("--anio", type=int, help="Año a procesar.")
    parser.add_argument("--trimestre", type=int, help="Trimestre a procesar.")
    parser.add_argument("--forzar", action="store_true", help="Fuerza nueva descarga de archivos ZIP.")
    parser.add_argument("--solo-eda", action="store_true", help="Ejecuta solo EDA sobre historico existente.")

    args = parser.parse_args()

    if args.solo_eda:
        crear_directorios()
        configurar_logging()
        resultado = ejecutar_eda()
    else:
        resultado = ejecutar_pipeline_completo(
            todos=args.todos,
            anio=args.anio,
            trimestre=args.trimestre,
            forzar_descarga=args.forzar,
        )

    print("\nPipeline finalizado.")
    print(f"Histórico: {resultado.historico}")
    print(f"Reporte calidad: {resultado.reporte_calidad}")
    print(f"Gráficos generados: {len(resultado.graficos)}")


if __name__ == "__main__":
    main()
