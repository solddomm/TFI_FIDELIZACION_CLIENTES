# Fidelización de Clientes Mediante Analítica Predictiva de Abandono en Centros Deportivos

## Descripción del proyecto

Este Trabajo Final Integrador (TFI) desarrolla un prototipo de analítica predictiva orientado a identificar alumnos con riesgo de abandono en centros deportivos de Jujuy.

La solución utiliza información relacionada con la asistencia, los pagos, la disciplina deportiva y la antigüedad de los alumnos para estimar la probabilidad de abandono mediante técnicas de Machine Learning.

El proyecto integra una base de datos PostgreSQL, procesos de generación y procesamiento de datos, entrenamiento y evaluación de modelos de clasificación supervisada, generación de predicciones y un dashboard interactivo desarrollado con Streamlit.

**Los datos utilizados son sintéticos**, generados con fines académicos para demostrar el funcionamiento integral de la solución. El prototipo no está conectado a centros deportivos reales ni utiliza información personal real.

## Objetivo general

Desarrollar una solución basada en Ciencia de Datos y analítica predictiva que permita estimar el riesgo de abandono de alumnos en centros deportivos y contribuir a la toma de decisiones orientadas a la fidelización.

## Alcance del prototipo

El MVP contempla las siguientes etapas:

1. Generación de datos sintéticos de alumnos, disciplinas, asistencias y pagos.
2. Almacenamiento y gestión de la información mediante PostgreSQL.
3. Procesamiento de datos y construcción de variables predictoras.
4. Análisis exploratorio de los datos.
5. Entrenamiento y evaluación de distintos algoritmos de clasificación supervisada.
6. Selección de un modelo y generación de predicciones.
7. Visualización de indicadores y resultados mediante un dashboard interactivo.

El sistema permite consultar información general e individual de los alumnos, visualizar niveles de riesgo y exportar información para su análisis.

## Tecnologías utilizadas

- Python 3.12.10
- Pandas
- NumPy
- Scikit-learn
- PostgreSQL 16
- Docker
- SQLAlchemy
- Psycopg2
- Streamlit
- Matplotlib
- Seaborn
- Altair
- Joblib
- ReportLab
- Openpyxl

## Arquitectura y flujo de trabajo

El proyecto se organiza en las siguientes etapas:

| Etapa | Descripción |
|---|---|
| Generación de datos | Creación de datos sintéticos de alumnos, disciplinas, asistencias y pagos. |
| Almacenamiento | Carga y gestión de los datos en PostgreSQL. |
| ETL y construcción de variables | Procesamiento de la información y preparación del conjunto de entrenamiento. |
| Análisis exploratorio | Análisis de distribuciones, características y relaciones entre variables. |
| Modelado | Preparación de datos, entrenamiento y evaluación de algoritmos de clasificación. |
| Predicciones | Estimación de probabilidades de abandono para los alumnos. |
| Dashboard | Visualización de indicadores, niveles de riesgo y fichas individuales. |

## Modelo predictivo y resultados

Se evaluaron distintos algoritmos de clasificación supervisada y se seleccionó una **Regresión Logística** como modelo final.

Para la clasificación binaria se estableció un umbral de decisión de 0,20, priorizando la detección de alumnos que presentan abandono según la definición operativa utilizada en el conjunto sintético.

En la evaluación final sobre el conjunto de prueba, compuesto por 750 alumnos, se obtuvieron los siguientes resultados:

| Métrica | Resultado |
|---|---:|
| Exactitud (Accuracy) | 64,27 % |
| Precisión (Precision) | 44,21 % |
| Sensibilidad (Recall) | 85,39 % |
| F1-score | 58,26 % |

La sensibilidad obtenida indica que el modelo identificó aproximadamente el 85,39 % de los casos positivos presentes en el conjunto de prueba.

Estos resultados corresponden a datos sintéticos y no representan una validación sobre alumnos reales.

## Dashboard interactivo

El prototipo incorpora un dashboard desarrollado con Streamlit que permite:

- Consultar la cantidad total de alumnos.
- Visualizar la distribución de alumnos según nivel de riesgo.
- Analizar los niveles de riesgo por disciplina.
- Filtrar información por disciplina, nivel de riesgo y nombre.
- Consultar fichas individuales con información de asistencia, pagos, antigüedad y probabilidad estimada de abandono.
- Exportar información individual en formatos PDF y Excel.

El dashboard utiliza un semáforo de riesgo independiente del umbral de clasificación binaria del modelo:

- **Riesgo bajo:** probabilidad inferior al 35 %.
- **Riesgo medio:** probabilidad desde el 35 % y menor al 65 %.
- **Riesgo alto:** probabilidad igual o superior al 65 %.

El sistema funciona como herramienta de consulta y apoyo a la toma de decisiones. No realiza contactos automáticos con alumnos ni ejecuta acciones de fidelización.

## Estructura del proyecto

```text
TFI_FIDELIZACION_CLIENTES/
├── data/
│   ├── raw/
│   └── processed/
├── sql/
├── src/
│   ├── 01_generar_datos.py
│   ├── 02_cargar_db.py
│   ├── 03_etl_features.py
│   ├── 04_analisis_exploratorio.py
│   ├── 05_preparacion_modelado.py
│   ├── 06_extender_datos.py
│   ├── 07_generar_predicciones.py
│   └── 08_resumen_csv.py
├── app/
│   └── dashboard.py
├── models/
├── docs/
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Requisitos y configuración

Para trabajar con el proyecto se requiere:

- Python 3.12.10.
- PostgreSQL 16.
- Docker.
- Visual Studio Code u otro entorno de desarrollo compatible.

Las dependencias de Python se encuentran declaradas en `requirements.txt`.

Para preparar el entorno virtual e instalar las dependencias:

```bash
python -m venv .venv
```

En Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

La configuración de conexión a PostgreSQL debe realizarse mediante las variables de entorno correspondientes, tomando como referencia el archivo `.env.example`.

No se deben publicar credenciales ni información sensible en el repositorio.

## Ejecución del dashboard

Una vez configurado el entorno y disponible la conexión a PostgreSQL, el dashboard puede iniciarse desde la carpeta raíz del proyecto mediante:

```bash
streamlit run app/dashboard.py
```

La aplicación permite consultar los datos y las predicciones almacenadas en la base de datos.

## Base de datos

El prototipo utiliza PostgreSQL y contempla cinco tablas principales:

- `disciplinas`
- `alumnos`
- `asistencias`
- `pagos`
- `predicciones`

La información utilizada en esta versión es sintética y tiene fines exclusivamente académicos.

## Consideraciones y limitaciones

- Los datos fueron generados artificialmente y no corresponden a registros de personas reales.
- La definición de abandono responde a un criterio operativo establecido para la construcción del conjunto sintético.
- Los resultados del modelo no deben interpretarse como evidencia de desempeño sobre poblaciones reales.
- El prototipo no incorpora integración con sistemas de gestión de centros deportivos.
- Las predicciones constituyen estimaciones y no determinan de manera definitiva el abandono de un alumno.
- La solución no ejecuta acciones automáticas de contacto ni intervenciones de fidelización.

## Estado del proyecto

El prototipo académico se encuentra desarrollado e integra las etapas de generación de datos sintéticos, almacenamiento en PostgreSQL, procesamiento, análisis exploratorio, modelado predictivo, generación de predicciones y visualización mediante un dashboard interactivo.

El repositorio contiene los archivos del proyecto y los recursos necesarios para documentar su implementación y funcionamiento.