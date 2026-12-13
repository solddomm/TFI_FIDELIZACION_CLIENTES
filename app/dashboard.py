from pathlib import Path
import os
from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
import joblib
import pandas as pd
import streamlit as st
import altair as alt

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# 1. CONFIGURACIÓN GENERAL

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="Sistema de Fidelización de Clientes",
    page_icon="📊",
    layout="wide"
)



# 1.1. IDENTIDAD VISUAL DEL DASHBOARD
st.markdown("""
<style>
.stApp {
    background-color: #17191F;
    color: #F2F0F7;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3, h4 {
    color: #B7A4E0 !important;
    font-weight: 650 !important;
}

h1 {
    letter-spacing: -0.8px;
}

p, label {
    color: #F2F0F7;
}

[data-testid="stMetric"] {
    background-color: #252832;
    border: 1px solid #393D49;
    border-radius: 12px;
    padding: 18px 20px;
}

[data-testid="stMetricLabel"] {
    color: #AAA6B8 !important;
}

[data-testid="stMetricValue"] {
    color: #B7A4E0 !important;
    font-weight: 700;
}

.stDownloadButton button,
.stButton button {
    background-color: #9278C6;
    color: #FFFFFF;
    border: 1px solid #9278C6;
    border-radius: 8px;
    font-weight: 600;
}

.stDownloadButton button:hover,
.stButton button:hover {
    background-color: #7D64B0;
    border-color: #7D64B0;
    color: #FFFFFF;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #252832;
    color: #F2F0F7;
    border-radius: 8px;
    border-color: #393D49;
}

[data-testid="stDataFrame"] {
    border: 1px solid #393D49;
    border-radius: 10px;
    overflow: hidden;
}

hr {
    border-color: #393D49;
}

[data-testid="stCaptionContainer"] {
    color: #AAA6B8;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# 2. CONEXIÓN CON POSTGRESQL

@st.cache_resource
def conectar_postgresql():

    postgres_db = os.getenv("POSTGRES_DB")
    postgres_user = os.getenv("POSTGRES_USER")
    postgres_password = os.getenv("POSTGRES_PASSWORD")
    postgres_host = os.getenv("POSTGRES_HOST")
    postgres_port = os.getenv("POSTGRES_PORT")

    if not all([
        postgres_db,
        postgres_user,
        postgres_password,
        postgres_host,
        postgres_port
    ]):
        raise ValueError(
            "Faltan variables de conexión en el archivo .env"
        )

    url_conexion = URL.create(
        drivername="postgresql+psycopg2",
        username=postgres_user,
        password=postgres_password,
        host=postgres_host,
        port=int(postgres_port),
        database=postgres_db
    )

    return create_engine(
        url_conexion,
        pool_pre_ping=True
    )


# 3. CARGA DEL MODELO Y SUS COMPONENTES

@st.cache_resource
def cargar_modelo():

    ruta_modelo = (
        BASE_DIR / "models" / "modelo_fidelizacion.joblib"
    )

    return joblib.load(ruta_modelo)


# 4. PREPARACIÓN DE VARIABLES PARA INTERPRETACIÓN

def preparar_variables_modelo(ficha, artefactos):

    datos = pd.DataFrame([{
        "dias_inactividad": ficha["dias_inactividad"],
        "asistencias_60_dias": ficha["asistencias_60_dias"],
        "variacion_asistencia": ficha["variacion_asistencia"],
        "inasistencias_60_dias": ficha["inasistencias_60_dias"],
        "demora_pago_dias": ficha["demora_pago_dias"],
        "tipo_disciplina": ficha["nombre_disciplina"],
        "antiguedad_meses": ficha["antiguedad_meses"]
    }])

    datos["variacion_asistencia_faltante"] = (
        datos["variacion_asistencia"].isna().astype(int)
    )

    datos["inasistencias_60_dias_faltante"] = (
        datos["inasistencias_60_dias"].isna().astype(int)
    )

    medianas = artefactos["medianas"]

    for columna, mediana in medianas.items():
        if columna in datos.columns:
            datos[columna] = datos[columna].fillna(mediana)

    codificador = artefactos["codificador"]

    codificadas = codificador.transform(
        datos[["tipo_disciplina"]]
    )

    nombres_codificados = (
        codificador.get_feature_names_out(["tipo_disciplina"])
    )

    df_codificado = pd.DataFrame(
        codificadas,
        columns=nombres_codificados,
        index=datos.index
    )

    datos = datos.drop(columns=["tipo_disciplina"])

    datos = pd.concat(
        [datos, df_codificado],
        axis=1
    )

    columnas_modelado = artefactos["columnas_modelado"]

    datos = datos.reindex(
        columns=columnas_modelado,
        fill_value=0
    )

    columnas_escalado = artefactos["columnas_escalado"]

    escalador = artefactos["escalador"]

    datos[columnas_escalado] = escalador.transform(
        datos[columnas_escalado]
    )

    return datos


# 5. NOMBRES COMPRENSIBLES PARA LOS FACTORES

def nombre_factor(columna):

    nombres = {
        "dias_inactividad": "Días de inactividad",
        "asistencias_60_dias": "Asistencias últimos 60 días",
        "variacion_asistencia": "Variación de asistencia",
        "inasistencias_60_dias": "Inasistencias últimos 60 días",
        "demora_pago_dias": "Demora de pago",
        "antiguedad_meses": "Antigüedad",
        "variacion_asistencia_faltante": (
            "Variación de asistencia no registrada"
        ),
        "inasistencias_60_dias_faltante": (
            "Inasistencias no aplicables o no registradas"
        )
    }

    if columna in nombres:
        return nombres[columna]

    if columna.startswith("tipo_disciplina_"):
        return "Disciplina: " + columna.replace(
            "tipo_disciplina_", ""
        )

    return columna.replace("_", " ").capitalize()


# 6. FACTORES GENERALES DEL MODELO

def obtener_importancia_general(artefactos):

    modelo = artefactos["modelo"]
    coeficientes = modelo.coef_[0]
    columnas = artefactos["columnas_modelado"]

    resultados = pd.DataFrame({
        "variable": columnas,
        "magnitud": np.abs(coeficientes)
    })

    resultados["factor"] = resultados["variable"].apply(
        lambda x: (
            "Disciplina"
            if x.startswith("tipo_disciplina_")
            else nombre_factor(x)
        )
    )

    importancia = (
        resultados
        .groupby("factor")["magnitud"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    return importancia


# 7. CONTRIBUCIONES INDIVIDUALES

def obtener_contribuciones_individuales(datos, artefactos):

    modelo = artefactos["modelo"]
    coeficientes = modelo.coef_[0]
    columnas = artefactos["columnas_modelado"]

    valores = datos.iloc[0].to_numpy(dtype=float)
    contribuciones = valores * coeficientes

    resultado = pd.DataFrame({
        "Variable": columnas,
        "Valor transformado": valores,
        "Contribución": contribuciones
    })

    resultado["Factor"] = resultado["Variable"].apply(
        nombre_factor
    )

    resultado = resultado.sort_values(
        "Contribución",
        ascending=False
    )

    return resultado


# 8. GENERACIÓN DE PDF INDIVIDUAL

def generar_pdf_ficha(
    ficha,
    probabilidad,
    riesgo,
    factores_positivos,
    factores_negativos
):

    buffer = BytesIO()

    documento = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm
    )

    estilos = getSampleStyleSheet()
    contenido = []

    contenido.append(
        Paragraph(
            "Sistema de Fidelización de Clientes",
            estilos["Title"]
        )
    )

    contenido.append(
        Paragraph(
            "Ficha individual del alumno",
            estilos["Heading2"]
        )
    )

    contenido.append(Spacer(1, 15))

    inasistencias = ficha["inasistencias_60_dias"]

    if pd.isna(inasistencias):
        inasistencias_texto = "No aplica"
    else:
        inasistencias_texto = str(int(inasistencias))

    demora = ficha["demora_pago_dias"]

    if demora is None or pd.isna(demora):
        demora_texto = "Sin información"
    else:
        demora_texto = f"{demora} días"

    estado_pago = ficha["estado_pago"]

    if estado_pago is None or pd.isna(estado_pago):
        estado_pago = "Sin información"

    datos = [
        ["Campo", "Información"],
        ["ID", str(ficha["id_alumno"])],
        ["Alumno", str(ficha["nombre_alumno"])],
        ["Disciplina", str(ficha["nombre_disciplina"])],
        ["Antigüedad", f'{ficha["antiguedad_meses"]} meses'],
        [
            "Asistencias (60 días)",
            str(ficha["asistencias_60_dias"])
        ],
        ["Inasistencias (60 días)", inasistencias_texto],
        [
            "Días de inactividad",
            str(ficha["dias_inactividad"])
        ],
        ["Demora de pago", demora_texto],
        ["Estado del pago de noviembre", str(estado_pago)],
        ["Probabilidad de abandono", f"{probabilidad:.2f}%"],
        ["Nivel de riesgo", riesgo.upper()]
    ]

    tabla = Table(
        datos,
        colWidths=[7 * cm, 9 * cm]
    )

    tabla.setStyle(TableStyle([
       ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#B7A4E0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    contenido.append(tabla)
    contenido.append(Spacer(1, 20))

    contenido.append(
        Paragraph(
            "Factores que aumentan el riesgo",
            estilos["Heading2"]
        )
    )

    for _, fila in factores_positivos.iterrows():

        factor = escape(str(fila["Factor"]))
        contribucion = float(fila["Contribución"])

        contenido.append(
            Paragraph(
                f"{factor}: {contribucion:.4f}",
                estilos["Normal"]
            )
        )

    contenido.append(Spacer(1, 12))

    contenido.append(
        Paragraph(
            "Factores que disminuyen el riesgo",
            estilos["Heading2"]
        )
    )

    for _, fila in factores_negativos.iterrows():

        factor = escape(str(fila["Factor"]))
        contribucion = float(fila["Contribución"])

        contenido.append(
            Paragraph(
                f"{factor}: {contribucion:.4f}",
                estilos["Normal"]
            )
        )

    contenido.append(Spacer(1, 20))

    contenido.append(
        Paragraph(
            "Las contribuciones representan asociaciones aprendidas "
            "por la Regresión Logística en la escala interna del modelo "
            "(log-odds). No representan causas demostradas del abandono.",
            estilos["Italic"]
        )
    )

    contenido.append(Spacer(1, 10))

    contenido.append(
        Paragraph(
            "Sistema de apoyo a la toma de decisiones. "
            "Las predicciones requieren interpretación y seguimiento humano.",
            estilos["Normal"]
        )
    )

    documento.build(contenido)

    buffer.seek(0)

    return buffer.getvalue()


# 9. GENERACIÓN DE EXCEL INDIVIDUAL

def generar_excel_ficha(
    ficha,
    probabilidad,
    riesgo,
    factores_positivos,
    factores_negativos
):

    buffer = BytesIO()

    inasistencias = ficha["inasistencias_60_dias"]

    if pd.isna(inasistencias):
        inasistencias_texto = "No aplica"
    else:
        inasistencias_texto = int(inasistencias)

    demora = ficha["demora_pago_dias"]

    if demora is None or pd.isna(demora):
        demora_texto = "Sin información"
    else:
        demora_texto = f"{demora} días"

    estado_pago = ficha["estado_pago"]

    if estado_pago is None or pd.isna(estado_pago):
        estado_pago = "Sin información"

    datos_ficha = {
        "Campo": [
            "ID",
            "Alumno",
            "Disciplina",
            "Antigüedad",
            "Asistencias (60 días)",
            "Inasistencias (60 días)",
            "Días de inactividad",
            "Demora de pago",
            "Estado del pago de noviembre",
            "Probabilidad de abandono",
            "Nivel de riesgo"
        ],
        "Información": [
            ficha["id_alumno"],
            ficha["nombre_alumno"],
            ficha["nombre_disciplina"],
            f'{ficha["antiguedad_meses"]} meses',
            ficha["asistencias_60_dias"],
            inasistencias_texto,
            ficha["dias_inactividad"],
            demora_texto,
            estado_pago,
            f"{probabilidad:.2f}%",
            riesgo.upper()
        ]
    }

    df_ficha = pd.DataFrame(datos_ficha)

    positivos = factores_positivos[
        ["Factor", "Contribución"]
    ].copy()

    positivos["Tipo"] = "Aumentan el riesgo"

    negativos = factores_negativos[
        ["Factor", "Contribución"]
    ].copy()

    negativos["Tipo"] = "Disminuyen el riesgo"

    df_factores = pd.concat(
        [positivos, negativos],
        ignore_index=True
    )

    df_factores = df_factores[
        ["Tipo", "Factor", "Contribución"]
    ]

    with pd.ExcelWriter(
        buffer,
        engine="openpyxl"
    ) as writer:

        df_ficha.to_excel(
            writer,
            sheet_name="Ficha individual",
            index=False
        )

        df_factores.to_excel(
            writer,
            sheet_name="Factores individuales",
            index=False
        )

        hoja_ficha = writer.sheets["Ficha individual"]
        hoja_factores = writer.sheets["Factores individuales"]

        hoja_ficha.freeze_panes = "A2"
        hoja_ficha.auto_filter.ref = hoja_ficha.dimensions

        hoja_ficha.column_dimensions["A"].width = 34
        hoja_ficha.column_dimensions["B"].width = 38

        hoja_factores.freeze_panes = "A2"
        hoja_factores.auto_filter.ref = hoja_factores.dimensions

        hoja_factores.column_dimensions["A"].width = 25
        hoja_factores.column_dimensions["B"].width = 42
        hoja_factores.column_dimensions["C"].width = 20

    buffer.seek(0)

    return buffer.getvalue()


# 9.1. GENERACIÓN DE EXCEL GRUPAL

def generar_excel_grupal(df_filtrado):

    buffer = BytesIO()

    # Copiar los datos para no modificar el DataFrame original.
    datos = df_filtrado.copy()

    # Convertir la probabilidad a porcentaje.
    datos["probabilidad_abandono"] = (
        datos["probabilidad_abandono"] * 100
    ).round(2)

    # Eliminar la fecha de predicción de la exportación.
    datos = datos.drop(
        columns=["fecha_prediccion"],
        errors="ignore"
    )

    # Renombrar las columnas.
    datos = datos.rename(columns={
        "id_alumno": "ID",
        "nombre_alumno": "Alumno",
        "nombre_disciplina": "Disciplina",
        "antiguedad_meses": "Antigüedad (meses)",
        "probabilidad_abandono": "Probabilidad de abandono (%)",
        "nivel_riesgo": "Nivel de riesgo"
    })

    # Capitalizar el nivel de riesgo.
    datos["Nivel de riesgo"] = (
        datos["Nivel de riesgo"].str.capitalize()
    )

    # Generar el archivo Excel.
    with pd.ExcelWriter(
        buffer,
        engine="openpyxl"
    ) as writer:

        datos.to_excel(
            writer,
            sheet_name="Alumnos filtrados",
            index=False
        )

        hoja = writer.sheets["Alumnos filtrados"]

        # Formato de la hoja.
        hoja.freeze_panes = "A2"
        hoja.auto_filter.ref = hoja.dimensions

        # Encabezados.
        for celda in hoja[1]:
            celda.font = celda.font.copy(bold=True)
            celda.alignment = celda.alignment.copy(
                horizontal="center"
            )

        # Ancho de columnas.
        anchos = {
            "A": 12,
            "B": 30,
            "C": 22,
            "D": 20,
            "E": 30,
            "F": 20
        }

        for columna, ancho in anchos.items():
            hoja.column_dimensions[columna].width = ancho

        # Formato de probabilidad.
        for celda in hoja["E"][1:]:
            celda.number_format = '0.00"%"'

    buffer.seek(0)

    return buffer.getvalue()

# 10. CARGA DE PREDICCIONES

@st.cache_data(ttl=60)
def cargar_predicciones():

    engine = conectar_postgresql()

    consulta = text("""
        SELECT
            a.id_alumno,
            a.nombre_alumno,
            d.nombre_disciplina,
            a.antiguedad_meses,
            p.probabilidad_abandono,
            p.nivel_riesgo,
            p.fecha_prediccion

        FROM predicciones p

        INNER JOIN alumnos a
            ON p.id_alumno = a.id_alumno

        INNER JOIN disciplinas d
            ON a.id_disciplina = d.id_disciplina

        WHERE p.fecha_prediccion = (
            SELECT MAX(fecha_prediccion)
            FROM predicciones
        )

        ORDER BY p.probabilidad_abandono DESC
    """)

    with engine.connect() as conexion:
        df = pd.read_sql_query(consulta, conexion)

    return df


@st.cache_data(ttl=60)
def cargar_ficha_alumno(id_alumno):

    engine = conectar_postgresql()

    consulta = text("""
        WITH corte AS (
            SELECT MAX(fecha_prediccion)::date AS fecha_corte
            FROM predicciones
        ),

        asistencia AS (
            SELECT
                id_alumno,

                COUNT(*) FILTER (
                    WHERE estado = 'presente'
                ) AS asistencias_60_dias,

                COUNT(*) FILTER (
                    WHERE estado = 'ausente'
                ) AS inasistencias_60_dias,

                COUNT(*) FILTER (
                    WHERE estado = 'presente'
                    AND fecha BETWEEN
                        DATE '2026-10-02' AND DATE '2026-10-31'
                ) AS asistencias_octubre,

                COUNT(*) FILTER (
                    WHERE estado = 'presente'
                    AND fecha BETWEEN
                        DATE '2026-11-01' AND DATE '2026-11-30'
                ) AS asistencias_noviembre,

                MAX(fecha) FILTER (
                    WHERE estado = 'presente'
                ) AS ultima_asistencia

            FROM asistencias, corte

            WHERE fecha BETWEEN
                corte.fecha_corte - INTERVAL '59 days'
                AND corte.fecha_corte

            GROUP BY id_alumno
        ),

        pago AS (
            SELECT
                id_alumno,
                fecha_vencimiento,
                fecha_pago,
                estado

            FROM pagos

            WHERE periodo = DATE '2026-11-01'
        )

        SELECT
            a.id_alumno,
            a.nombre_alumno,
            d.nombre_disciplina,
            a.antiguedad_meses,

            c.fecha_corte,

            COALESCE(s.asistencias_60_dias, 0)
                AS asistencias_60_dias,

            CASE
                WHEN LOWER(d.nombre_disciplina)
                    IN ('gimnasio', 'boxeo')
                THEN NULL
                ELSE COALESCE(s.inasistencias_60_dias, 0)
            END AS inasistencias_60_dias,

            COALESCE(s.asistencias_octubre, 0)
                AS asistencias_octubre,

            COALESCE(s.asistencias_noviembre, 0)
                AS asistencias_noviembre,

            COALESCE(
                c.fecha_corte - s.ultima_asistencia,
                60
            ) AS dias_inactividad,

            p.fecha_vencimiento,
            p.fecha_pago,
            p.estado AS estado_pago,

            pr.probabilidad_abandono,
            pr.nivel_riesgo

        FROM alumnos a

        INNER JOIN disciplinas d
            ON a.id_disciplina = d.id_disciplina

        CROSS JOIN corte c

        LEFT JOIN asistencia s
            ON a.id_alumno = s.id_alumno

        LEFT JOIN pago p
            ON a.id_alumno = p.id_alumno

        INNER JOIN predicciones pr
            ON a.id_alumno = pr.id_alumno
            AND pr.fecha_prediccion::date = c.fecha_corte

        WHERE a.id_alumno = :id_alumno
    """)

    with engine.connect() as conexion:

        df_ficha = pd.read_sql_query(
            consulta,
            conexion,
            params={"id_alumno": int(id_alumno)}
        )

    if df_ficha.empty:
        return None

    ficha = df_ficha.iloc[0].to_dict()

    # Variación porcentual: se conserva para el modelo,
    # pero no se muestra en la ficha ni en las exportaciones.

    octubre = ficha["asistencias_octubre"]
    noviembre = ficha["asistencias_noviembre"]

    if octubre == 0 and noviembre == 0:
        ficha["variacion_asistencia"] = 0.0

    elif octubre == 0 and noviembre > 0:
        ficha["variacion_asistencia"] = None

    else:
        ficha["variacion_asistencia"] = (
            (noviembre - octubre) / octubre
        ) * 100

    # Demora de pago

    fecha_vencimiento = ficha["fecha_vencimiento"]
    fecha_pago = ficha["fecha_pago"]
    estado_pago = ficha["estado_pago"]
    fecha_corte = ficha["fecha_corte"]

    if estado_pago == "pagado" and fecha_pago is not None:

        ficha["demora_pago_dias"] = max(
            (fecha_pago - fecha_vencimiento).days,
            0
        )

    elif fecha_vencimiento is not None:

        ficha["demora_pago_dias"] = (
            fecha_corte - fecha_vencimiento
        ).days

    else:
        ficha["demora_pago_dias"] = None

    return ficha


# 11. ENCABEZADO

st.title("Sistema de Fidelización de Clientes")

st.subheader(
    "Predicción y análisis del riesgo de abandono de alumnos"
)

st.markdown(
    """
    Dashboard de análisis predictivo para identificar alumnos
    según su probabilidad estimada de abandono.
    """
)

st.divider()


# 12. CARGA Y VALIDACIÓN DE DATOS

try:

    df = cargar_predicciones()

    if df.empty:
        st.warning("No hay predicciones disponibles.")
        st.stop()

except Exception as error:

    st.error(
        f"Error al conectar o consultar PostgreSQL: {error}"
    )
    st.stop()


# 13. INDICADORES GENERALES

total_alumnos = len(df)

cantidad_bajo = (df["nivel_riesgo"] == "bajo").sum()
cantidad_medio = (df["nivel_riesgo"] == "medio").sum()
cantidad_alto = (df["nivel_riesgo"] == "alto").sum()

porcentaje_bajo = cantidad_bajo / total_alumnos * 100
porcentaje_medio = cantidad_medio / total_alumnos * 100
porcentaje_alto = cantidad_alto / total_alumnos * 100

st.subheader("Indicadores generales")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total de alumnos",
    f"{total_alumnos:,}".replace(",", ".")
)

col2.metric(
    "Riesgo bajo",
    f"{cantidad_bajo:,}".replace(",", "."),
    f"{porcentaje_bajo:.2f}%"
)

col3.metric(
    "Riesgo medio",
    f"{cantidad_medio:,}".replace(",", "."),
    f"{porcentaje_medio:.2f}%"
)

col4.metric(
    "Riesgo alto",
    f"{cantidad_alto:,}".replace(",", "."),
    f"{porcentaje_alto:.2f}%"
)



# 14. GRÁFICO DE DISTRIBUCIÓN DE RIESGOS

st.divider()
st.subheader("Distribución de niveles de riesgo")

distribucion = pd.DataFrame({
    "Nivel de riesgo": ["Bajo", "Medio", "Alto"],
    "Cantidad de alumnos": [
        cantidad_bajo,
        cantidad_medio,
        cantidad_alto
    ]
})

col_grafico, col_tabla = st.columns([2, 1])

with col_grafico:

    grafico_riesgos = alt.Chart(distribucion).mark_bar(
        cornerRadiusTopLeft=5,
        cornerRadiusTopRight=5
    ).encode(
        x=alt.X(
            "Nivel de riesgo:N",
            sort=["Bajo", "Medio", "Alto"],
            title=None
        ),
        y=alt.Y(
            "Cantidad de alumnos:Q",
            title="Cantidad de alumnos"
        ),
        color=alt.Color(
            "Nivel de riesgo:N",
            scale=alt.Scale(
                domain=["Bajo", "Medio", "Alto"],
                range=["#198754", "#FFC107", "#DC3545"]
            ),
            legend=None
        ),
        tooltip=[
            alt.Tooltip("Nivel de riesgo:N"),
            alt.Tooltip("Cantidad de alumnos:Q")
        ]
    ).properties(
        height=330
    )

    st.altair_chart(
        grafico_riesgos,
        use_container_width=True
    )

with col_tabla:

    st.dataframe(
        distribucion,
        hide_index=True,
        use_container_width=True
    )


# 15. ANÁLISIS POR DISCIPLINA

st.divider()
st.subheader("Análisis de riesgo por disciplina")

distribucion_disciplina = pd.crosstab(
    df["nombre_disciplina"],
    df["nivel_riesgo"]
)

orden_riesgos = ["bajo", "medio", "alto"]

distribucion_disciplina = distribucion_disciplina.reindex(
    columns=orden_riesgos,
    fill_value=0
)

datos_disciplina = (
    distribucion_disciplina
    .reset_index()
    .melt(
        id_vars="nombre_disciplina",
        var_name="Nivel de riesgo",
        value_name="Cantidad de alumnos"
    )
)

grafico_disciplina = alt.Chart(datos_disciplina).mark_bar().encode(
    x=alt.X(
        "nombre_disciplina:N",
        title="Disciplina",
        sort=sorted(df["nombre_disciplina"].unique().tolist())
    ),
    y=alt.Y(
        "Cantidad de alumnos:Q",
        title="Cantidad de alumnos"
    ),
    color=alt.Color(
        "Nivel de riesgo:N",
        scale=alt.Scale(
            domain=["bajo", "medio", "alto"],
            range=["#198754", "#FFC107", "#DC3545"]
        ),
        legend=alt.Legend(title="Nivel de riesgo")
    ),
    tooltip=[
        alt.Tooltip("nombre_disciplina:N", title="Disciplina"),
        alt.Tooltip("Nivel de riesgo:N"),
        alt.Tooltip("Cantidad de alumnos:Q")
    ]
).properties(
    height=380
)

st.altair_chart(
    grafico_disciplina,
    use_container_width=True
)


# 16. FACTORES GENERALES DEL MODELO

st.divider()
st.subheader("Factores influyentes del modelo")

try:

    artefactos = cargar_modelo()

    importancia = obtener_importancia_general(artefactos)

    st.markdown(
        """
        Variables con mayor magnitud media absoluta de sus
        coeficientes en la Regresión Logística.
        """
    )

    grafico_importancia = alt.Chart(importancia).mark_bar(
        color="#B7A4E0",
        cornerRadiusEnd=5
    ).encode(
        x=alt.X(
            "magnitud:Q",
            title="Magnitud media absoluta"
        ),
        y=alt.Y(
            "factor:N",
            sort="-x",
            title=None
        ),
        tooltip=[
            alt.Tooltip("factor:N", title="Factor"),
            alt.Tooltip("magnitud:Q", title="Magnitud", format=".4f")
        ]
    ).properties(
        height=350
    )

    st.altair_chart(
        grafico_importancia,
        use_container_width=True
    )

    st.dataframe(
        importancia.rename(columns={
            "factor": "Factor",
            "magnitud": "Magnitud media del coeficiente"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "La magnitud de los coeficientes indica la intensidad "
        "de la relación aprendida por el modelo. No representa "
        "causalidad ni importancia medida mediante permutación."
    )

except Exception as error:

    st.error(
        f"No se pudieron calcular los factores generales: {error}"
    )

# 17. TABLA DE ALUMNOS Y FILTROS

st.divider()
st.subheader("Consulta de alumnos")

col_filtro1, col_filtro2, col_filtro3 = st.columns(3)

with col_filtro1:

    disciplinas = ["Todas"] + sorted(
        df["nombre_disciplina"].dropna().unique().tolist()
    )

    filtro_disciplina = st.selectbox(
        "Disciplina",
        disciplinas
    )

with col_filtro2:

    riesgos = ["Todos", "bajo", "medio", "alto"]

    filtro_riesgo = st.selectbox(
        "Nivel de riesgo",
        riesgos
    )

with col_filtro3:

    filtro_nombre = st.text_input(
        "Buscar alumno por nombre"
    )


df_filtrado = df.copy()

if filtro_disciplina != "Todas":

    df_filtrado = df_filtrado[
        df_filtrado["nombre_disciplina"] == filtro_disciplina
    ]

if filtro_riesgo != "Todos":

    df_filtrado = df_filtrado[
        df_filtrado["nivel_riesgo"] == filtro_riesgo
    ]

if filtro_nombre.strip():

    df_filtrado = df_filtrado[
        df_filtrado["nombre_alumno"].str.contains(
            filtro_nombre.strip(),
            case=False,
            na=False
        )
    ]


# 18. PRESENTACIÓN DE RESULTADOS

fecha_actualizacion = pd.to_datetime(
    df["fecha_prediccion"]
).max().strftime("%d/%m/%Y")

st.caption(
    f"Última actualización de predicciones: {fecha_actualizacion}"
)

st.write(
    f"Alumnos encontrados: **{len(df_filtrado)}**"
)

df_tabla = df_filtrado.copy()

df_tabla["probabilidad_abandono"] = (
    df_tabla["probabilidad_abandono"] * 100
).round(2)

df_tabla["nivel_riesgo"] = (
    df_tabla["nivel_riesgo"].str.capitalize()
)

df_tabla = df_tabla.drop(
    columns=["fecha_prediccion"]
)

df_tabla = df_tabla.rename(columns={
    "id_alumno": "ID",
    "nombre_alumno": "Alumno",
    "nombre_disciplina": "Disciplina",
    "antiguedad_meses": "Antigüedad (meses)",
    "probabilidad_abandono": "Probabilidad de abandono (%)",
    "nivel_riesgo": "Nivel de riesgo"
})

st.dataframe(
    df_tabla,
    hide_index=True,
    use_container_width=True
)


# EXPORTACIÓN GRUPAL A EXCEL

st.markdown("#### Exportar resultados de la consulta")

excel_grupal = generar_excel_grupal(df_filtrado)

st.download_button(
    label="📊 Descargar alumnos filtrados en Excel",
    data=excel_grupal,
    file_name="reporte_grupal_fidelizacion.xlsx",
    mime=(
        "application/vnd.openxmlformats-officedocument."
        "spreadsheetml.sheet"
    ),
    use_container_width=True,
    disabled=df_filtrado.empty
)

# 19. FICHA INDIVIDUAL DEL ALUMNO

st.divider()
st.subheader("Ficha individual del alumno")

if not df_filtrado.empty:

    alumnos_opciones = (
        df_filtrado[
            ["id_alumno", "nombre_alumno"]
        ]
        .drop_duplicates()
        .sort_values("nombre_alumno")
    )

    nombres_alumnos = {
        int(fila.id_alumno):
        f"{fila.nombre_alumno} (ID: {fila.id_alumno})"
        for fila in alumnos_opciones.itertuples()
    }

    id_seleccionado = st.selectbox(
        "Seleccionar alumno",
        options=alumnos_opciones["id_alumno"].tolist(),
        format_func=lambda x: nombres_alumnos[int(x)]
    )

    try:

        ficha = cargar_ficha_alumno(id_seleccionado)

        if ficha is None:

            st.warning(
                "No se encontró información del alumno."
            )

        else:

            st.markdown(
                f"### {ficha['nombre_alumno']}"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "ID del alumno",
                ficha["id_alumno"]
            )

            col2.metric(
                "Disciplina",
                ficha["nombre_disciplina"]
            )

            col3.metric(
                "Antigüedad",
                f"{ficha['antiguedad_meses']} meses"
            )

            st.markdown("#### Asistencia")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Asistencias (60 días)",
                ficha["asistencias_60_dias"]
            )

            inasistencias = ficha["inasistencias_60_dias"]

            col2.metric(
                "Inasistencias (60 días)",
                "No aplica"
                if pd.isna(inasistencias)
                else int(inasistencias)
            )

            col3.metric(
                "Días de inactividad",
                ficha["dias_inactividad"]
            )

            st.markdown("#### Pagos")

            demora = ficha["demora_pago_dias"]

            if demora is None or pd.isna(demora):
                demora_texto = "Sin información"
            else:
                demora_texto = f"{demora} días"

            st.write(
                f"**Demora de pago:** {demora_texto}"
            )

            st.write(
                f"**Estado del pago de noviembre:** "
                f"{ficha['estado_pago']}"
            )

            st.markdown("#### Resultado predictivo")

            probabilidad = (
                float(ficha["probabilidad_abandono"]) * 100
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Probabilidad de abandono",
                f"{probabilidad:.2f}%"
            )

            riesgo = ficha["nivel_riesgo"]

            with col2:

                if riesgo == "bajo":
                    st.success("VERDE - RIESGO BAJO")

                elif riesgo == "medio":
                    st.warning("AMARILLO - RIESGO MEDIO")

                else:
                    st.error("ROJO - RIESGO ALTO")


            # FACTORES DE LA PREDICCIÓN INDIVIDUAL

            st.markdown(
                "#### Factores de la predicción individual"
            )

            # Se carga el modelo aquí también para que
            # la ficha no dependa del bloque de factores generales.

            artefactos = cargar_modelo()

            datos_modelo = preparar_variables_modelo(
                ficha,
                artefactos
            )

            contribuciones = obtener_contribuciones_individuales(
                datos_modelo,
                artefactos
            )

            factores_positivos = (
                contribuciones[
                    contribuciones["Contribución"] > 0
                ]
                .head(5)
            )

            factores_negativos = (
                contribuciones[
                    contribuciones["Contribución"] < 0
                ]
                .tail(5)
                .sort_values("Contribución")
            )

            col_positivos, col_negativos = st.columns(2)

            with col_positivos:

                st.markdown(
                    "**Contribuyen a aumentar el riesgo estimado**"
                )

                if not factores_positivos.empty:

                    st.dataframe(
                        factores_positivos[
                            ["Factor", "Contribución"]
                        ].rename(columns={
                            "Contribución": "Contribución al modelo"
                        }),
                        hide_index=True,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No se identificaron contribuciones positivas."
                    )

            with col_negativos:

                st.markdown(
                    "**Contribuyen a disminuir el riesgo estimado**"
                )

                if not factores_negativos.empty:

                    st.dataframe(
                        factores_negativos[
                            ["Factor", "Contribución"]
                        ].rename(columns={
                            "Contribución": "Contribución al modelo"
                        }),
                        hide_index=True,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No se identificaron contribuciones negativas."
                    )

            st.caption(
                "Las contribuciones se calculan en la escala interna "
                "del modelo (log-odds). Son asociaciones aprendidas "
                "por la Regresión Logística, no causas demostradas "
                "del abandono."
            )


            # 20. EXPORTACIÓN INDIVIDUAL

            st.markdown("#### Exportar ficha individual")

            col_pdf, col_excel = st.columns(2)

            with col_pdf:

                pdf = generar_pdf_ficha(
                    ficha,
                    probabilidad,
                    riesgo,
                    factores_positivos,
                    factores_negativos
                )

                st.download_button(
                    label="📄 Descargar ficha en PDF",
                    data=pdf,
                    file_name=(
                        f"ficha_alumno_{ficha['id_alumno']}.pdf"
                    ),
                    mime="application/pdf",
                    use_container_width=True
                )

            with col_excel:

                excel = generar_excel_ficha(
                    ficha,
                    probabilidad,
                    riesgo,
                    factores_positivos,
                    factores_negativos
                )

                st.download_button(
                    label="📊 Descargar ficha en Excel",
                    data=excel,
                    file_name=(
                        f"ficha_alumno_{ficha['id_alumno']}.xlsx"
                    ),
                    mime=(
                        "application/vnd.openxmlformats-officedocument."
                        "spreadsheetml.sheet"
                    ),
                    use_container_width=True
                )

    except Exception as error:

        st.error(
            f"No se pudo cargar la ficha individual: {error}"
        )

else:

    st.info(
        "No hay alumnos que coincidan con los filtros seleccionados."
    )


# 21. PIE DE PÁGINA

st.divider()

st.caption(
    "Sistema de apoyo a la toma de decisiones. "
    "Las predicciones son estimaciones y requieren "
    "interpretación y seguimiento humano."
)