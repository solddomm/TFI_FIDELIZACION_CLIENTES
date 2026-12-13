from pathlib import Path
import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# 1. CONFIGURACIÓN GENERAL

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_SALIDA = BASE_DIR / "data" / "processed" / "dataset_entrenamiento.csv"

RUTA_VALIDACION = BASE_DIR / "data" / "processed" / "validacion_dataset.txt"


# 2. CARGAR VARIABLES DE ENTORNO

load_dotenv(BASE_DIR / ".env")

POSTGRES_DB = os.getenv("POSTGRES_DB")
POSTGRES_USER = os.getenv("POSTGRES_USER")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
POSTGRES_HOST = os.getenv("POSTGRES_HOST")
POSTGRES_PORT = os.getenv("POSTGRES_PORT")


VARIABLES_REQUERIDAS = {
    "POSTGRES_DB": POSTGRES_DB,
    "POSTGRES_USER": POSTGRES_USER,
    "POSTGRES_PASSWORD": POSTGRES_PASSWORD,
    "POSTGRES_HOST": POSTGRES_HOST,
    "POSTGRES_PORT": POSTGRES_PORT,
}

VARIABLES_FALTANTES = [
    nombre
    for nombre, valor in VARIABLES_REQUERIDAS.items()
    if not valor
]

if VARIABLES_FALTANTES:
    raise ValueError(
        f"Faltan variables en el archivo .env: {VARIABLES_FALTANTES}"
    )


# 3. CONEXIÓN CON POSTGRESQL

URL_CONEXION = URL.create(
    drivername="postgresql+psycopg2",
    username=POSTGRES_USER,
    password=POSTGRES_PASSWORD,
    host=POSTGRES_HOST,
    port=int(POSTGRES_PORT),
    database=POSTGRES_DB
)

engine = create_engine(URL_CONEXION)

# 4. CONFIGURACIÓN DE FECHAS DEL PROYECTO

# Fecha de corte para calcular las variables predictoras
FECHA_CORTE = pd.to_datetime("01-07-2026", format="%d-%m-%Y")

# Período histórico de 60 días
INICIO_HISTORIAL = pd.to_datetime("02-05-2026", format="%d-%m-%Y")
FIN_HISTORIAL = pd.to_datetime("30-06-2026", format="%d-%m-%Y")

# Período de mayo
INICIO_MAYO = pd.to_datetime("02-05-2026", format="%d-%m-%Y")
FIN_MAYO = pd.to_datetime("31-05-2026", format="%d-%m-%Y")

# Período de junio
INICIO_JUNIO = pd.to_datetime("01-06-2026", format="%d-%m-%Y")
FIN_JUNIO = pd.to_datetime("30-06-2026", format="%d-%m-%Y")

# Período futuro utilizado para construir la variable objetivo
INICIO_TARGET = pd.to_datetime("02-07-2026", format="%d-%m-%Y")
FIN_TARGET = pd.to_datetime("31-07-2026", format="%d-%m-%Y")

# Vencimiento del pago de junio
VENCIMIENTO_JUNIO = pd.to_datetime("10-06-2026", format="%d-%m-%Y")

# 5. LECTURA DE TABLAS DESDE POSTGRESQL

def leer_tabla(nombre_tabla):
    """
    Lee una tabla de PostgreSQL y devuelve
    su contenido en un DataFrame.
    """

    consulta = text(
        f"SELECT * FROM public.{nombre_tabla}"
    )

    with engine.connect() as conexion:
        df = pd.read_sql(consulta, conexion)

    print(
        f"Tabla {nombre_tabla}: "
        f"{len(df)} registros leídos."
    )

    return df

# 6. CARGA DE TABLAS PARA EL PROCESO ETL

def cargar_datos():

    df_disciplinas = leer_tabla("disciplinas")
    df_alumnos = leer_tabla("alumnos")
    df_asistencias = leer_tabla("asistencias")
    df_pagos = leer_tabla("pagos")

    return (
        df_disciplinas,
        df_alumnos,
        df_asistencias,
        df_pagos
    )

# 7. PREPARACIÓN DE LAS COLUMNAS DE FECHAS

def preparar_datos(df_asistencias, df_pagos):

    # Convertir fechas de asistencias
    df_asistencias["fecha"] = pd.to_datetime(
        df_asistencias["fecha"],
        errors="raise"
    )

    # Convertir el período mensual
    df_pagos["periodo"] = pd.to_datetime(
        df_pagos["periodo"],
        errors="raise"
    )

    # Convertir fechas de vencimiento y pago
    for columna in ["fecha_vencimiento", "fecha_pago"]:
        df_pagos[columna] = pd.to_datetime(
            df_pagos[columna],
            errors="raise"
        )

    return df_asistencias, df_pagos

# 8. NORMALIZACIÓN DE LOS ESTADOS

def normalizar_estados(df_asistencias, df_pagos):

    df_asistencias["estado"] = (
        df_asistencias["estado"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df_pagos["estado"] = (
        df_pagos["estado"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return df_asistencias, df_pagos

# 9. CÁLCULO DE DÍAS DE INACTIVIDAD

def calcular_dias_inactividad(df_alumnos, df_asistencias):

    # Filtrar las asistencias presentes del período histórico
    asistencias_presentes = df_asistencias[
        (df_asistencias["estado"] == "presente") &
        (df_asistencias["fecha"] >= INICIO_HISTORIAL) &
        (df_asistencias["fecha"] <= FIN_HISTORIAL)
    ]

    # Obtener la última asistencia de cada alumno
    ultima_asistencia = (
        asistencias_presentes
        .groupby("id_alumno")["fecha"]
        .max()
        .reset_index()
    )

    ultima_asistencia = ultima_asistencia.rename(
        columns={"fecha": "ultima_asistencia"}
    )

    # Incorporar la última asistencia a la tabla de alumnos
    df_alumnos = df_alumnos.merge(
        ultima_asistencia,
        on="id_alumno",
        how="left"
    )

    # Calcular los días transcurridos desde la última asistencia
    df_alumnos["dias_inactividad"] = (
        FECHA_CORTE - df_alumnos["ultima_asistencia"]
    ).dt.days

    # Si no tuvo asistencias en el período histórico, queda como nulo
    df_alumnos.loc[
        df_alumnos["ultima_asistencia"].isna(),
        "dias_inactividad"
    ] = pd.NA

    return df_alumnos

# 10. CÁLCULO DE ASISTENCIAS DE LOS ÚLTIMOS 60 DÍAS

def calcular_asistencias_60_dias(df_alumnos, df_asistencias):

    # Filtrar las asistencias presentes del período histórico
    asistencias_presentes = df_asistencias[
        (df_asistencias["estado"] == "presente") &
        (df_asistencias["fecha"] >= INICIO_HISTORIAL) &
        (df_asistencias["fecha"] <= FIN_HISTORIAL)
    ]

    # Contar las asistencias presentes de cada alumno
    cantidad_asistencias = (
        asistencias_presentes
        .groupby("id_alumno")
        .size()
        .reset_index(name="asistencias_60_dias")
    )

    # Incorporar los resultados a la tabla de alumnos
    df_alumnos = df_alumnos.merge(
        cantidad_asistencias,
        on="id_alumno",
        how="left"
    )

    # Los alumnos sin asistencias registradas tienen valor cero
    df_alumnos["asistencias_60_dias"] = (
        df_alumnos["asistencias_60_dias"]
        .fillna(0)
        .astype(int)
    )

    return df_alumnos

# 11. CÁLCULO DE VARIACIÓN DE ASISTENCIA

def calcular_variacion_asistencia(df_alumnos, df_asistencias):

    # Filtrar las asistencias presentes de mayo
    asistencias_mayo = df_asistencias[
        (df_asistencias["estado"] == "presente") &
        (df_asistencias["fecha"] >= INICIO_MAYO) &
        (df_asistencias["fecha"] <= FIN_MAYO)
    ]

    # Contar las asistencias de mayo por alumno
    conteo_mayo = (
        asistencias_mayo
        .groupby("id_alumno")
        .size()
        .reset_index(name="asistencias_mayo")
    )

    # Filtrar las asistencias presentes de junio
    asistencias_junio = df_asistencias[
        (df_asistencias["estado"] == "presente") &
        (df_asistencias["fecha"] >= INICIO_JUNIO) &
        (df_asistencias["fecha"] <= FIN_JUNIO)
    ]

    # Contar las asistencias de junio por alumno
    conteo_junio = (
        asistencias_junio
        .groupby("id_alumno")
        .size()
        .reset_index(name="asistencias_junio")
    )

    # Incorporar ambos conteos a la tabla de alumnos
    df_alumnos = df_alumnos.merge(
        conteo_mayo,
        on="id_alumno",
        how="left"
    )

    df_alumnos = df_alumnos.merge(
        conteo_junio,
        on="id_alumno",
        how="left"
    )

    # Los alumnos sin asistencias en un mes reciben cero
    df_alumnos["asistencias_mayo"] = (
        df_alumnos["asistencias_mayo"].fillna(0).astype(int)
    )

    df_alumnos["asistencias_junio"] = (
        df_alumnos["asistencias_junio"].fillna(0).astype(int)
    )

    # Calcular la variación porcentual
    df_alumnos["variacion_asistencia"] = pd.NA

    # Si no asistió en ninguno de los dos meses, la variación es 0
    ambos_sin_asistencia = (
        (df_alumnos["asistencias_mayo"] == 0) &
        (df_alumnos["asistencias_junio"] == 0)
    )

    df_alumnos.loc[
        ambos_sin_asistencia,
        "variacion_asistencia"
    ] = 0.0

    # Si tuvo asistencias en mayo, calcular la variación
    con_asistencia_mayo = df_alumnos["asistencias_mayo"] > 0

    df_alumnos.loc[
        con_asistencia_mayo,
        "variacion_asistencia"
    ] = (
        (
            df_alumnos.loc[con_asistencia_mayo, "asistencias_junio"] -
            df_alumnos.loc[con_asistencia_mayo, "asistencias_mayo"]
        ) /
        df_alumnos.loc[con_asistencia_mayo, "asistencias_mayo"]
    ) * 100

    # Verificar alumnos sin asistencias en mayo y con asistencias en junio
    sin_base_comparacion = (
        (df_alumnos["asistencias_mayo"] == 0) &
        (df_alumnos["asistencias_junio"] > 0)
    )

    print(
        "Alumnos sin asistencias en mayo y con asistencias en junio:",
        sin_base_comparacion.sum()
    )

    # Redondear a dos decimales
    df_alumnos["variacion_asistencia"] = (
        df_alumnos["variacion_asistencia"].astype("Float64").round(2)
    )

    # Eliminar columnas auxiliares
    df_alumnos = df_alumnos.drop(
        columns=["asistencias_mayo", "asistencias_junio"]
    )

    return df_alumnos

# 12. CÁLCULO DE INASISTENCIAS DE LOS ÚLTIMOS 60 DÍAS

def calcular_inasistencias_60_dias(df_alumnos, df_asistencias):

    # Filtrar las inasistencias del período histórico
    inasistencias = df_asistencias[
        (df_asistencias["estado"] == "ausente") &
        (df_asistencias["fecha"] >= INICIO_HISTORIAL) &
        (df_asistencias["fecha"] <= FIN_HISTORIAL)
    ]

    # Contar las inasistencias de cada alumno
    cantidad_inasistencias = (
        inasistencias
        .groupby("id_alumno")
        .size()
        .reset_index(name="inasistencias_60_dias")
    )

    # Incorporar los resultados a la tabla de alumnos
    df_alumnos = df_alumnos.merge(
        cantidad_inasistencias,
        on="id_alumno",
        how="left"
    )

    # Identificar las disciplinas que no registran ausencias
    disciplinas_sin_registro = (
    df_alumnos["tipo_disciplina"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["gym", "gimnasio", "boxeo"])
    )

    # Para las demás disciplinas, los alumnos sin ausencias tienen cero
    df_alumnos.loc[
        ~disciplinas_sin_registro,
        "inasistencias_60_dias"
    ] = (
        df_alumnos.loc[
            ~disciplinas_sin_registro,
            "inasistencias_60_dias"
        ].fillna(0)
    )

    # En Gym y Boxeo el valor queda como nulo
    df_alumnos.loc[
        disciplinas_sin_registro,
        "inasistencias_60_dias"
    ] = pd.NA

    return df_alumnos

# 13. CÁLCULO DE DEMORA EN EL PAGO

def calcular_demora_pago(df_alumnos, df_pagos):

    # Seleccionar los pagos correspondientes a junio de 2026
    pagos_junio = df_pagos[
        df_pagos["periodo"] == pd.to_datetime(
            "01-06-2026",
            format="%d-%m-%Y",
        )
    ].copy()

    # Calcular la demora según la fecha de pago
    pagos_junio["demora_pago_dias"] = (
        pagos_junio["fecha_pago"] - VENCIMIENTO_JUNIO
    ).dt.days

    # Si pagó antes o en la fecha de vencimiento, la demora es cero
    pagos_junio.loc[
        pagos_junio["demora_pago_dias"] < 0,
        "demora_pago_dias"
    ] = 0

    # Si no pagó al momento del corte, asignar 21 días
    pagos_junio.loc[
        (
            pagos_junio["fecha_pago"].isna() |
            (pagos_junio["fecha_pago"] > FECHA_CORTE)
        ),
        "demora_pago_dias"
    ] = 21

    # Conservar únicamente las columnas necesarias
    pagos_junio = pagos_junio[
        ["id_alumno", "demora_pago_dias"]
    ]

    # Incorporar la demora a la tabla de alumnos
    df_alumnos = df_alumnos.merge(
        pagos_junio,
        on="id_alumno",
        how="left"
    )

    return df_alumnos

# 14. INCORPORAR EL TIPO DE DISCIPLINA

def incorporar_tipo_disciplina(df_alumnos, df_disciplinas):

    # Seleccionar las columnas necesarias
    disciplinas = df_disciplinas[
        ["id_disciplina", "nombre_disciplina"]
    ].copy()

    # Unir alumnos con disciplinas
    df_alumnos = df_alumnos.merge(
        disciplinas,
        on="id_disciplina",
        how="left"
    )

    # Renombrar la columna para el dataset final
    df_alumnos = df_alumnos.rename(
        columns={"nombre_disciplina": "tipo_disciplina"}
    )

    return df_alumnos

# 15. CONSTRUCCIÓN DE LA VARIABLE OBJETIVO

def calcular_abandona(df_alumnos, df_asistencias, df_pagos):

    # Filtrar las asistencias presentes de julio
    asistencias_julio = df_asistencias[
        (df_asistencias["estado"] == "presente") &
        (df_asistencias["fecha"] >= INICIO_TARGET) &
        (df_asistencias["fecha"] <= FIN_TARGET)
    ]

    # Identificar alumnos que asistieron durante julio
    alumnos_asistieron = asistencias_julio[
        "id_alumno"
    ].unique()

    # Seleccionar los pagos correspondientes a julio
    pagos_julio = df_pagos[
        df_pagos["periodo"] == pd.to_datetime(
            "01-07-2026",
         format="%d-%m-%Y"
        )
    ].copy()

    # Identificar alumnos que regularizaron el pago de julio
    alumnos_pagaron = pagos_julio[
        (pagos_julio["estado"] == "pagado") &
        (pagos_julio["fecha_pago"] <= FIN_TARGET)
    ]["id_alumno"].unique()

    # Identificar alumnos sin asistencia durante julio
    sin_asistencia = ~df_alumnos["id_alumno"].isin(
        alumnos_asistieron
    )

    # Identificar alumnos que no regularizaron el pago
    sin_pago = ~df_alumnos["id_alumno"].isin(
        alumnos_pagaron
    )

    # Abandona solamente si se cumplen ambas condiciones
    df_alumnos["abandona"] = (
        sin_asistencia & sin_pago
    ).astype(int)

    return df_alumnos

# 16. SELECCIÓN DE COLUMNAS DEL DATASET FINAL

def seleccionar_columnas_finales(df_alumnos):

    columnas_finales = [
        "id_alumno",
        "nombre_alumno",
        "dias_inactividad",
        "asistencias_60_dias",
        "variacion_asistencia",
        "inasistencias_60_dias",
        "demora_pago_dias",
        "tipo_disciplina",
        "antiguedad_meses",
        "abandona"
    ]

    # Verificar que todas las columnas necesarias existan
    columnas_faltantes = [
        columna
        for columna in columnas_finales
        if columna not in df_alumnos.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            f"Faltan columnas para construir el dataset: {columnas_faltantes}"
        )

    # Conservar únicamente las columnas aprobadas y en el orden establecido
    df_dataset = df_alumnos[columnas_finales].copy()

    return df_dataset

# 17. VALIDACIÓN DEL DATASET

def validar_dataset(df_dataset):

    errores = []

    # 1. Verificar cantidad de registros
    if len(df_dataset) != 5000:
        errores.append(
            f"Se esperaban 5000 alumnos y se encontraron {len(df_dataset)}."
        )

    # 2. Verificar cantidad y orden de columnas
    columnas_esperadas = [
        "id_alumno",
        "nombre_alumno",
        "dias_inactividad",
        "asistencias_60_dias",
        "variacion_asistencia",
        "inasistencias_60_dias",
        "demora_pago_dias",
        "tipo_disciplina",
        "antiguedad_meses",
        "abandona"
    ]

    if list(df_dataset.columns) != columnas_esperadas:
        errores.append(
            "Las columnas no coinciden con las esperadas o están desordenadas."
        )

    # 3. Verificar identificadores duplicados
    if df_dataset["id_alumno"].duplicated().any():
        errores.append("Existen identificadores de alumnos duplicados.")

    # 4. Verificar valores de la variable objetivo
    valores_abandona = set(df_dataset["abandona"].dropna().unique())

    if not valores_abandona.issubset({0, 1}):
        errores.append(
            "La variable abandona contiene valores distintos de 0 y 1."
        )

    if df_dataset["abandona"].isna().any():
        errores.append("La variable abandona contiene valores nulos.")

    # 5. Verificar valores negativos
    columnas_no_negativas = [
        "dias_inactividad",
        "asistencias_60_dias",
        "inasistencias_60_dias",
        "demora_pago_dias",
        "antiguedad_meses"
    ]

    for columna in columnas_no_negativas:

        if (df_dataset[columna].dropna() < 0).any():
            errores.append(
                f"La columna {columna} contiene valores negativos."
            )

    # 6. Verificar los valores nulos de variacion_asistencia
    if df_dataset["variacion_asistencia"].isna().sum() != 5:
        errores.append(
            "La columna variacion_asistencia no contiene los 5 nulos esperados."
        )

    # 7. Verificar los valores nulos de inasistencias_60_dias
    if df_dataset["inasistencias_60_dias"].isna().sum() != 1938:
        errores.append(
            "La columna inasistencias_60_dias no contiene los "
            "1938 nulos esperados."
        )

    # 8. Verificar columnas que no deben tener valores nulos
    columnas_sin_nulos = [
        "id_alumno",
        "nombre_alumno",
        "asistencias_60_dias",
        "demora_pago_dias",
        "tipo_disciplina",
        "antiguedad_meses",
        "abandona"
    ]

    for columna in columnas_sin_nulos:

        if df_dataset[columna].isna().any():
            errores.append(
                f"La columna {columna} contiene valores nulos."
            )

    # 9. Informar resultados
    if errores:
        mensaje = "\n".join(errores)

        raise ValueError(
            f"El dataset contiene errores:\n{mensaje}"
        )

    print("Validación del dataset: correcta.")
    print(f"Cantidad de alumnos: {len(df_dataset)}")
    print(f"Cantidad de columnas: {len(df_dataset.columns)}")
    print("No hay identificadores duplicados.")
    print("La variable objetivo contiene valores válidos.")
    print("Los valores nulos coinciden con los esperados.")
    print("Las columnas están completas y en el orden correcto.")

    return True


# 18. GUARDAR EL DATASET PROCESADO

def guardar_dataset(df_dataset):

    # Crear la carpeta de salida si todavía no existe
    RUTA_SALIDA.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Guardar el dataset en formato CSV
    df_dataset.to_csv(
        RUTA_SALIDA,
        index=False,
        encoding="utf-8"
    )

    print(f"Dataset guardado correctamente en: {RUTA_SALIDA}")

# 19. GENERAR INFORME DE VALIDACIÓN

def generar_informe_validacion(df_dataset):

    # Crear la carpeta de salida si no existe
    RUTA_VALIDACION.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Construir el contenido del informe
    informe = [
        "INFORME DE VALIDACIÓN DEL DATASET",
        "=" * 40,
        "",
        f"Cantidad de alumnos: {len(df_dataset)}",
        f"Cantidad de columnas: {len(df_dataset.columns)}",
        "",
        "DISTRIBUCIÓN DE LA VARIABLE OBJETIVO",
        "-" * 40,
        str(df_dataset["abandona"].value_counts().sort_index()),
        "",
        "PORCENTAJE DE ABANDONO Y PERMANENCIA",
        "-" * 40,
        str(
            (df_dataset["abandona"].value_counts(normalize=True) * 100)
            .sort_index()
            .round(2)
        ),
        "",
        "VALORES NULOS POR COLUMNA",
        "-" * 40,
        str(df_dataset.isna().sum()),
        "",
        "TIPOS DE DATOS",
        "-" * 40,
        str(df_dataset.dtypes)
    ]

    # Guardar el informe en un archivo de texto
    RUTA_VALIDACION.write_text(
        "\n".join(informe),
        encoding="utf-8"
    )

    print(f"Informe de validación guardado en: {RUTA_VALIDACION}")

# 20. FUNCIÓN PRINCIPAL DEL PROCESO ETL

def main():

    print("\nINICIANDO PROCESO ETL")
    print("=" * 40)

    # 1. Cargar los datos desde PostgreSQL
    df_disciplinas, df_alumnos, df_asistencias, df_pagos = cargar_datos()

    # 2. Preparar las columnas de fechas
    df_asistencias, df_pagos = preparar_datos(
        df_asistencias,
        df_pagos
    )

    # 3. Normalizar los estados
    df_asistencias, df_pagos = normalizar_estados(
        df_asistencias,
        df_pagos
    )

    # 4. Incorporar el tipo de disciplina
    df_alumnos = incorporar_tipo_disciplina(
        df_alumnos,
        df_disciplinas
    )

    # 5. Calcular las variables predictoras
    df_alumnos = calcular_dias_inactividad(
        df_alumnos,
        df_asistencias
    )

    df_alumnos = calcular_asistencias_60_dias(
        df_alumnos,
        df_asistencias
    )

    df_alumnos = calcular_variacion_asistencia(
        df_alumnos,
        df_asistencias
    )

    df_alumnos = calcular_inasistencias_60_dias(
        df_alumnos,
        df_asistencias
    )

    df_alumnos = calcular_demora_pago(
        df_alumnos,
        df_pagos
    )

    # 6. Construir la variable objetivo
    df_alumnos = calcular_abandona(
        df_alumnos,
        df_asistencias,
        df_pagos
    )

    # 7. Seleccionar las columnas definitivas
    df_dataset = seleccionar_columnas_finales(df_alumnos)

    # 8. Validar el dataset
    validar_dataset(df_dataset)

    # 9. Guardar el dataset
    guardar_dataset(df_dataset)

    # 10. Generar el informe de validación
    generar_informe_validacion(df_dataset)

    print("\nPROCESO ETL FINALIZADO")
    print("=" * 40)

# 21. EJECUCIÓN DEL PROGRAMA

if __name__ == "__main__":
    main()