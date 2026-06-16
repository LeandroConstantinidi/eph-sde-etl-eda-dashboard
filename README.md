# PP2_EPH — Pipeline ETL + EDA + Dashboard

## Objetivo

Este proyecto integra:

1. Pipeline ETL.
2. EDA automático.
3. Dashboard Streamlit.

Flujo:

Microdatos INDEC → ETL → historico_SDE.csv → EDA → gráficos/reportes → Streamlit.

## Archivos

- `pipeline_etl_eda.py`: módulo principal del pipeline integrado.
- `app.py`: dashboard Streamlit.
- `requirements.txt`: librerías necesarias.
- `README.md`: instrucciones.

## Instalación

Abrir terminal en la carpeta del proyecto y ejecutar:

```powershell
pip install -r requirements.txt
```

## Ejecutar Streamlit

```powershell
python -m streamlit run app.py
```

## Modo recomendado para la presentación

En el panel lateral de Streamlit seleccionar:

```text
Procesar todos los períodos históricos configurados
```

Luego presionar:

```text
Ejecutar pipeline
```

## Ejecutar por consola

Procesar todos los períodos configurados:

```powershell
python pipeline_etl_eda.py --todos
```

Procesar un trimestre:

```powershell
python pipeline_etl_eda.py --anio 2025 --trimestre 4
```

Ejecutar solo EDA sobre un histórico existente:

```powershell
python pipeline_etl_eda.py --solo-eda
```

## Carpetas generadas

- `datos_eph/`: ZIP y archivos TXT descargados.
- `resultados_eph/`: histórico, reportes y hallazgos.
- `graficos_eda/`: gráficos generados por el EDA.
- `logs/`: registro de ejecución.

## Mejoras incorporadas en esta versión

- Cambio de pestaña: `Operativo futuro` ahora se llama `Indicadores operativos futuros`.
- Se agrega aclaración visible sobre alcance territorial: AGLOMERADO 18, no Santiago Capital por separado.
- Se agrega aclaración visible sobre ingresos nominales.
- El resumen inicial muestra una tabla ejecutiva y deja la base completa en un desplegable.
- El gráfico rápido inicial prioriza actividad, empleo e inactividad para evitar mezclar escalas poco comparables.
- Se agregan textos metodológicos en las pestañas de EDA, calidad, validaciones y hallazgos.

## Aclaraciones metodológicas

- El análisis corresponde al AGLOMERADO 18: Santiago del Estero - La Banda.
- No estima Santiago Capital por separado.
- Los ingresos son nominales.
- La correlación es exploratoria y no implica causalidad.
- Los indicadores operativos de encuestadores requieren una base interna de la DGEyC.
