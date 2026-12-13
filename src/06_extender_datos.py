from pathlib import Path
import os

import ast
import random
from itertools import combinations
import pandas as pd
import numpy as np

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# 1. CONFIGURACIÓN GENERAL

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_DISCIPLINAS = BASE_DIR / "data" / "raw" / "disciplinas.csv"
RUTA_ALUMNOS = BASE_DIR / "data" / "raw" / "alumnos.csv"

RUTA_SALIDA_ASISTENCIAS = (
    BASE_DIR / "data" / "processed" / "asistencias_extension.csv"
)

RUTA_SALIDA_PAGOS = (
    BASE_DIR / "data" / "processed" / "pagos_extension.csv"
)

FECHA_INICIO = pd.to_datetime(
    "01-08-2026",
    format="%d-%m-%Y"
)

FECHA_CORTE = pd.to_datetime(
    "30-11-2026",
    format="%d-%m-%Y"
)

SEMILLA_EXTENSION = 20261208

# PROBABILIDADES DE ASISTENCIA PARA LA EXTENSIÓN
# Valores organizados por perfil y mes.

# Clases programadas:
# Probabilidad de asistir a cada clase.

# Clases programadas:
# Probabilidad mensual de asistir a cada clase.

probabilidades_asistencia_clases = {
    "comprometido": {
        8: 0.60,
        9: 0.70,
        10: 0.80,
        11: 0.85
    },
    "perdida_gradual": {
        8: 0.25,
        9: 0.30,
        10: 0.40,
        11: 0.50
    },
    "dificultades_economicas_horarias": {
        8: 0.15,
        9: 0.20,
        10: 0.25,
        11: 0.30
    },
    "riesgo_creciente": {
        8: 0.05,
        9: 0.04,
        10: 0.03,
        11: 0.02
    }
}

# Gimnasio y Boxeo:
# Probabilidad de realizar al menos un acceso durante la semana.

probabilidades_acceso_flexible = {
    "comprometido": {
        8: 0.65,
        9: 0.75,
        10: 0.85,
        11: 0.90
    },
    "perdida_gradual": {
        8: 0.30,
        9: 0.40,
        10: 0.50,
        11: 0.60
    },
    "dificultades_economicas_horarias": {
        8: 0.20,
        9: 0.25,
        10: 0.30,
        11: 0.35
    },
    "riesgo_creciente": {
        8: 0.06,
        9: 0.05,
        10: 0.04,
        11: 0.03
    }
}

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

# 4. VERIFICAR CONEXIÓN

try:
    with engine.connect() as conexion:

        nombre_bd = conexion.execute(
            text("SELECT current_database()")
        ).scalar_one()

    print(
        f"Conexión exitosa con PostgreSQL: {nombre_bd}"
    )

except Exception as error:
    raise ConnectionError(
        f"No se pudo conectar con PostgreSQL: {error}"
    ) from error


# 5. LEER ALUMNOS Y DISCIPLINAS DESDE POSTGRESQL

def leer_datos_existentes():

    with engine.connect() as conexion:

        df_alumnos = pd.read_sql(
            text("""
                SELECT
                    id_alumno,
                    nombre_alumno,
                    id_disciplina,
                    antiguedad_meses
                FROM public.alumnos
                ORDER BY id_alumno
            """),
            conexion
        )

        df_disciplinas = pd.read_sql(
            text("""
                SELECT
                    id_disciplina,
                    nombre_disciplina
                FROM public.disciplinas
                ORDER BY id_disciplina
            """),
            conexion
        )

    print(f"Alumnos leídos: {len(df_alumnos)}")
    print(f"Disciplinas leídas: {len(df_disciplinas)}")

    return df_alumnos, df_disciplinas


# 6. VALIDAR LOS DATOS EXISTENTES

def validar_datos_existentes(df_alumnos, df_disciplinas):

    if len(df_alumnos) != 5000:
        raise ValueError(
            f"Se esperaban 5000 alumnos y se encontraron {len(df_alumnos)}."
        )

    if df_alumnos["id_alumno"].duplicated().any():
        raise ValueError(
            "Existen alumnos con identificadores duplicados."
        )

    if len(df_disciplinas) != 9:
        raise ValueError(
            f"Se esperaban 9 disciplinas y se encontraron {len(df_disciplinas)}."
        )

    if df_disciplinas["id_disciplina"].duplicated().any():
        raise ValueError(
            "Existen disciplinas con identificadores duplicados."
        )

    disciplinas_validas = set(
        df_disciplinas["id_disciplina"]
    )

    if not set(
        df_alumnos["id_disciplina"]
    ).issubset(disciplinas_validas):

        raise ValueError(
            "Existen alumnos asociados a disciplinas inexistentes."
        )

    print(
        "Validación de alumnos y disciplinas: correcta."
    )


# 7. VERIFICAR EL ESTADO ACTUAL DE ASISTENCIAS Y PAGOS

def verificar_estado_actual_db():

    with engine.connect() as conexion:

        estado_asistencias = conexion.execute(
            text("""
                SELECT
                    COUNT(*) AS cantidad,
                    MIN(fecha) AS fecha_minima,
                    MAX(fecha) AS fecha_maxima
                FROM public.asistencias
            """)
        ).mappings().one()

        estado_pagos = conexion.execute(
            text("""
                SELECT
                    COUNT(*) AS cantidad,
                    MIN(periodo) AS periodo_minimo,
                    MAX(periodo) AS periodo_maximo
                FROM public.pagos
            """)
        ).mappings().one()

        df_pagos_julio = pd.read_sql(
            text("""
                SELECT
                    id_alumno,
                    fecha_vencimiento,
                    fecha_pago,
                    estado
                FROM public.pagos
                WHERE periodo = '2026-07-01'
                ORDER BY id_alumno
            """),
            conexion
        )

    print("\nESTADO ACTUAL DE POSTGRESQL")
    print("=" * 40)

    print(
        f"Asistencias: {estado_asistencias['cantidad']} registros"
    )

    print(
        f"Período de asistencias: "
        f"{estado_asistencias['fecha_minima'].strftime('%d-%m-%Y')} a "
        f"{estado_asistencias['fecha_maxima'].strftime('%d-%m-%Y')}"
    )

    print(
        f"Pagos: {estado_pagos['cantidad']} registros"
    )

    print(
        f"Períodos de pagos: "
        f"{estado_pagos['periodo_minimo'].strftime('%d-%m-%Y')} a "
        f"{estado_pagos['periodo_maximo'].strftime('%d-%m-%Y')}"
    )

    if len(df_pagos_julio) != 5000:
        raise ValueError(
            "Se esperaban 5000 pagos de julio. "
            f"Se encontraron {len(df_pagos_julio)}."
        )

    if df_pagos_julio["id_alumno"].duplicated().any():
        raise ValueError(
            "Existen alumnos con más de un pago registrado en julio."
        )

    print(
        "Pagos de julio: 5000 registros verificados."
    )

    return df_pagos_julio




# 8. RECONSTRUIR PERFILES DE COMPORTAMIENTO

def reconstruir_perfiles(df_alumnos):

    rng = np.random.default_rng(42)

    cantidad_alumnos = 5000

    if len(df_alumnos) != cantidad_alumnos:
        raise ValueError(
            "No se pueden reconstruir los perfiles: "
            "la cantidad de alumnos no es 5000."
        )

    # Verificar que los identificadores mantengan
    # el orden original de generación
    if df_alumnos["id_alumno"].tolist() != list(range(1, 5001)):
        raise ValueError(
            "Los identificadores de alumnos no coinciden "
            "con el orden original de generación."
        )

    # Repetir la asignación original de disciplinas
    ids_disciplinas = [
        1, 2, 3, 4, 5, 6, 7, 8, 9
    ]

    probabilidades_disciplinas = [
        0.30, 0.12, 0.12, 0.08, 0.08,
        0.07, 0.07, 0.08, 0.08
    ]

    rng.choice(
        ids_disciplinas,
        size=cantidad_alumnos,
        p=probabilidades_disciplinas
    )

    # Repetir la generación original de antigüedad
    rng.integers(
        low=1,
        high=61,
        size=cantidad_alumnos
    )

    # Reconstruir los perfiles originales
    perfiles = [
        "comprometido",
        "perdida_gradual",
        "dificultades_economicas_horarias",
        "riesgo_creciente"
    ]

    probabilidades_perfiles = [
        0.25, 0.25, 0.25, 0.25
    ]

    perfiles_asignados = rng.choice(
        perfiles,
        size=cantidad_alumnos,
        p=probabilidades_perfiles
    )

    perfil_por_alumno = dict(
        zip(
            df_alumnos["id_alumno"],
            perfiles_asignados
        )
    )

    print("\nPERFILES RECONSTRUIDOS")
    print("=" * 40)

    print(
        pd.Series(perfil_por_alumno).value_counts()
    )

    if len(perfil_por_alumno) != cantidad_alumnos:
        raise ValueError(
            "La cantidad de perfiles reconstruidos no coincide."
        )

    print(
        "\nReconstrucción de perfiles: correcta."
    )

    return perfil_por_alumno


# 9. RECONSTRUIR DÍAS DE CLASE

def reconstruir_dias_clase(df_alumnos):

    ruta_generador = BASE_DIR / "src" / "01_generar_datos.py"

    if not ruta_generador.exists():
        raise FileNotFoundError(
            f"No se encontró el generador original: {ruta_generador}"
        )

    # Leer el código original sin ejecutarlo
    arbol = ast.parse(
        ruta_generador.read_text(encoding="utf-8")
    )

    listas = {}

    for nodo in ast.walk(arbol):

        if isinstance(nodo, ast.Assign):

            for objetivo in nodo.targets:

                if isinstance(objetivo, ast.Name):
                    if objetivo.id in ["nombres", "apellidos"]:
                        listas[objetivo.id] = ast.literal_eval(nodo.value)

    if not all(
        nombre in listas
        for nombre in ["nombres", "apellidos"]
    ):
        raise ValueError(
            "No se pudieron recuperar las listas originales de nombres."
        )

    # Reproducir la selección original de nombres
    generador = random.Random(42)

    combinaciones_nombres = [
        f"{nombre} {apellido}"
        for nombre in listas["nombres"]
        for apellido in listas["apellidos"]
    ]

    generador.sample(combinaciones_nombres, 5000)

    # Reproducir las combinaciones originales de días
    dias_semana = range(6)

    combinaciones_dos_dias = list(
        combinations(dias_semana, 2)
    )

    combinaciones_tres_dias = list(
        combinations(dias_semana, 3)
    )

    dias_clase_por_alumno = {}

    for alumno in df_alumnos.itertuples(index=False):

        id_alumno = alumno.id_alumno
        id_disciplina = alumno.id_disciplina

        # Gimnasio y Boxeo no tienen clases programadas
        if id_disciplina in [1, 8]:
            continue

        # Pilates puede tener 2 o 3 clases
        if id_disciplina == 2:
            cantidad_clases = generador.choice([2, 3])
        else:
            cantidad_clases = 2

        if cantidad_clases == 2:
            dias_elegidos = generador.choice(
                combinaciones_dos_dias
            )
        else:
            dias_elegidos = generador.choice(
                combinaciones_tres_dias
            )

        dias_clase_por_alumno[id_alumno] = dias_elegidos

    # Validar la cantidad de horarios reconstruidos
    cantidad_esperada = df_alumnos[
        ~df_alumnos["id_disciplina"].isin([1, 8])
    ].shape[0]

    if len(dias_clase_por_alumno) != cantidad_esperada:
        raise ValueError(
            "La cantidad de horarios reconstruidos no coincide."
        )

    print("\nDÍAS DE CLASE RECONSTRUIDOS")
    print("=" * 40)
    print(
        f"Alumnos con días fijos: {len(dias_clase_por_alumno)}"
    )
    print("Reconstrucción de horarios: correcta.")

    return dias_clase_por_alumno

# 9. EJECUTAR VERIFICACIONES Y RECONSTRUCCIÓN

df_alumnos, df_disciplinas = leer_datos_existentes()

validar_datos_existentes(
    df_alumnos,
    df_disciplinas
)

df_pagos_julio = verificar_estado_actual_db()

perfil_por_alumno = reconstruir_perfiles(df_alumnos)

dias_clase_por_alumno = reconstruir_dias_clase(df_alumnos)


# 10. GENERAR ASISTENCIAS DE AGOSTO A NOVIEMBRE

def generar_asistencias_extension(
    df_alumnos,
    perfil_por_alumno,
    dias_clase_por_alumno
):

    rng_extension = np.random.default_rng(SEMILLA_EXTENSION)

    # Calendario de lunes a sábado
    fechas = pd.date_range(
        start=FECHA_INICIO,
        end=FECHA_CORTE,
        freq="D"
    )

    fechas_asistencias = [
        fecha
        for fecha in fechas
        if fecha.weekday() in range(6)
    ]

    registros = []

    # A. CLASES PROGRAMADAS

    for alumno in df_alumnos.itertuples(index=False):

        id_alumno = alumno.id_alumno
        id_disciplina = alumno.id_disciplina

        # Gimnasio y Boxeo se procesan aparte
        if id_disciplina in [1, 8]:
            continue

        perfil = perfil_por_alumno[id_alumno]
        dias_clase = dias_clase_por_alumno[id_alumno]

        for fecha in fechas_asistencias:

            if fecha.weekday() in dias_clase:

                mes = fecha.month

                probabilidad = (
                    probabilidades_asistencia_clases[perfil][mes]
                )

                if rng_extension.random() < probabilidad:
                    estado = "presente"
                else:
                    estado = "ausente"

                registros.append({
                    "id_alumno": id_alumno,
                    "fecha": fecha.strftime("%d-%m-%Y"),
                    "estado": estado
                })

    # B. AGRUPAR FECHAS EN BLOQUES SEMANALES

    bloques_semanales = {}

    for fecha in fechas_asistencias:

        inicio_semana = fecha - pd.Timedelta(
            days=fecha.weekday()
        )

        clave = inicio_semana

        if clave not in bloques_semanales:
            bloques_semanales[clave] = []

        bloques_semanales[clave].append(fecha)

    # C. ACCESOS FLEXIBLES: GIMNASIO Y BOXEO

    for alumno in df_alumnos.itertuples(index=False):

        id_alumno = alumno.id_alumno
        id_disciplina = alumno.id_disciplina

        if id_disciplina not in [1, 8]:
            continue

        perfil = perfil_por_alumno[id_alumno]

        # Máximo semanal según disciplina
        max_accesos = 5 if id_disciplina == 1 else 3

        for inicio_semana, fechas_bloque in bloques_semanales.items():

            mes = fechas_bloque[0].month

            probabilidad = (
                probabilidades_acceso_flexible[perfil][mes]
            )

            # Determinar si realiza al menos un acceso
            if rng_extension.random() < probabilidad:

                maximo_disponible = min(
                    max_accesos,
                    len(fechas_bloque)
                )

                cantidad_accesos = int(
                    rng_extension.integers(
                        1,
                        maximo_disponible + 1
                    )
                )

                indices_elegidos = rng_extension.choice(
                    len(fechas_bloque),
                    size=cantidad_accesos,
                    replace=False
                )

                fechas_elegidas = [
                    fechas_bloque[int(indice)]
                    for indice in indices_elegidos
                ]

                for fecha in sorted(fechas_elegidas):

                    registros.append({
                        "id_alumno": id_alumno,
                        "fecha": fecha.strftime("%d-%m-%Y"),
                        "estado": "presente"
                    })

    # D. CONVERTIR A DATAFRAME

    df_asistencias = pd.DataFrame(
        registros,
        columns=[
            "id_alumno",
            "fecha",
            "estado"
        ]
    )

    # E. VALIDACIONES

    if df_asistencias.empty:
        raise ValueError(
            "No se generaron registros de asistencia."
        )

    if df_asistencias["id_alumno"].isna().any():
        raise ValueError(
            "Hay registros sin identificador de alumno."
        )

    if df_asistencias.duplicated(
        subset=["id_alumno", "fecha"]
    ).any():
        raise ValueError(
            "Hay alumnos con más de un registro en la misma fecha."
        )

    if not df_asistencias["id_alumno"].isin(
        df_alumnos["id_alumno"]
    ).all():
        raise ValueError(
            "Hay asistencias de alumnos inexistentes."
        )

    if not df_asistencias["estado"].isin(
        ["presente", "ausente"]
    ).all():
        raise ValueError(
            "Hay estados de asistencia no permitidos."
        )

    fechas_validas = pd.to_datetime(
        df_asistencias["fecha"],
        format="%d-%m-%Y"
    )

    if not (
        (fechas_validas >= FECHA_INICIO) &
        (fechas_validas <= FECHA_CORTE)
    ).all():
        raise ValueError(
            "Hay fechas fuera del período de extensión."
        )

    if (fechas_validas.dt.day_of_week == 6).any():
        raise ValueError(
            "Se encontraron registros correspondientes a domingos."
        )

    # Comprobar que Gimnasio y Boxeo no tengan ausencias
    df_validacion = df_asistencias.merge(
        df_alumnos[["id_alumno", "id_disciplina"]],
        on="id_alumno",
        how="left"
    )

    if (
        df_validacion["id_disciplina"].isin([1, 8]) &
        (df_validacion["estado"] == "ausente")
    ).any():
        raise ValueError(
            "Gimnasio o Boxeo tienen registros de ausencia."
        )

    # Comprobar calendario completo de clases programadas
    for alumno in df_alumnos.itertuples(index=False):

        if alumno.id_disciplina in [1, 8]:
            continue

        dias_clase = dias_clase_por_alumno[alumno.id_alumno]

        cantidad_esperada = sum(
            fecha.weekday() in dias_clase
            for fecha in fechas_asistencias
        )

        cantidad_generada = (
            df_asistencias["id_alumno"] == alumno.id_alumno
        ).sum()

        if cantidad_generada != cantidad_esperada:
            raise ValueError(
                f"Calendario incompleto para el alumno "
                f"{alumno.id_alumno}."
            )

    # Comprobar máximos semanales de accesos flexibles
    accesos = df_validacion[
        df_validacion["id_disciplina"].isin([1, 8])
    ].copy()

    fechas_accesos = pd.to_datetime(
        accesos["fecha"],
        format="%d-%m-%Y"
    )

    accesos["mes"] = fechas_accesos.dt.month
    accesos["anio"] = fechas_accesos.dt.year

    accesos["inicio_semana"] = (
        fechas_accesos
        - pd.to_timedelta(
            fechas_accesos.dt.day_of_week,
            unit="D"
        )
    )

    accesos_por_semana = accesos.groupby(
        ["id_alumno", "inicio_semana"]
    ).size()

    disciplinas_por_alumno = df_alumnos.set_index(
        "id_alumno"
    )["id_disciplina"]

    for (id_alumno, inicio_semana), cantidad in (
        accesos_por_semana.items()
    ):

        id_disciplina = disciplinas_por_alumno.loc[id_alumno]

        maximo = 5 if id_disciplina == 1 else 3

        if cantidad > maximo:
            raise ValueError(
                f"El alumno {id_alumno} supera el máximo "
                "de accesos semanales."
            )

    # F. RESUMEN Y GUARDADO

    df_asistencias["fecha"] = fechas_validas.dt.strftime(
        "%d-%m-%Y"
    )

    print("\nRESUMEN DE ASISTENCIAS GENERADAS")
    print("=" * 45)

    print(
        f"Total de registros: {len(df_asistencias)}"
    )

    print(
        "Presentes:",
        (df_asistencias["estado"] == "presente").sum()
    )

    print(
        "Ausentes:",
        (df_asistencias["estado"] == "ausente").sum()
    )

    print("\nRegistros por mes:")

    df_asistencias["mes"] = pd.to_datetime(
        df_asistencias["fecha"],
        format="%d-%m-%Y"
    ).dt.strftime("%m-%Y")

    print(
        df_asistencias["mes"].value_counts().sort_index()
    )

    df_asistencias = df_asistencias.drop(
        columns=["mes"]
    )

    # Crear carpeta de salida si no existe
    RUTA_SALIDA_ASISTENCIAS.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df_asistencias.to_csv(
        RUTA_SALIDA_ASISTENCIAS,
        index=False,
        encoding="utf-8"
    )

    print(
        f"\nArchivo guardado en: {RUTA_SALIDA_ASISTENCIAS}"
    )

    print("Validaciones de asistencias superadas.")

    return df_asistencias


# 11. EJECUTAR GENERACIÓN DE ASISTENCIAS

df_asistencias_extension = generar_asistencias_extension(
    df_alumnos,
    perfil_por_alumno,
    dias_clase_por_alumno
)


# 12. ANALIZAR ASISTENCIAS POR PERFIL Y MES

df_revision = df_asistencias_extension.copy()

# Incorporar disciplina
df_revision = df_revision.merge(
    df_alumnos[["id_alumno", "id_disciplina"]],
    on="id_alumno",
    how="left"
)

# Incorporar perfil reconstruido
df_revision["perfil"] = df_revision["id_alumno"].map(
    perfil_por_alumno
)

# Obtener mes de cada asistencia
df_revision["fecha"] = pd.to_datetime(
    df_revision["fecha"],
    format="%d-%m-%Y"
)

df_revision["mes"] = df_revision["fecha"].dt.strftime(
    "%m-%Y"
)

# Separar clases programadas de accesos flexibles
df_revision["tipo_disciplina"] = np.where(
    df_revision["id_disciplina"].isin([1, 8]),
    "Flexible",
    "Programada"
)

# A. CLASES PROGRAMADAS
df_programadas = df_revision[
    df_revision["tipo_disciplina"] == "Programada"
].copy()

resumen_programadas = pd.crosstab(
    [
        df_programadas["mes"],
        df_programadas["perfil"]
    ],
    df_programadas["estado"]
)

resumen_programadas["total"] = (
    resumen_programadas["presente"]
    + resumen_programadas["ausente"]
)

resumen_programadas["porcentaje_presentes"] = (
    resumen_programadas["presente"]
    / resumen_programadas["total"]
    * 100
).round(2)

print("\nASISTENCIA POR PERFIL Y MES: CLASES PROGRAMADAS")
print("=" * 65)
print(resumen_programadas.to_string())


# B. GIMNASIO Y BOXEO
# Solo registran accesos realizados, no ausencias.

df_flexibles = df_revision[
    df_revision["tipo_disciplina"] == "Flexible"
].copy()

resumen_flexibles = (
    df_flexibles
    .groupby(["mes", "perfil"])
    .agg(
        accesos=("id_alumno", "size"),
        alumnos_con_acceso=("id_alumno", "nunique")
    )
)

print("\nACCESOS POR PERFIL Y MES: GIMNASIO Y BOXEO")
print("=" * 65)
print(resumen_flexibles.to_string())


# GENERAR PAGOS DE AGOSTO A NOVIEMBRE DE 2026

def generar_pagos_extension(
    df_alumnos,
    df_pagos_julio,
    perfil_por_alumno
):

    rng_pagos = np.random.default_rng(
        SEMILLA_EXTENSION + 1
    )

    # Probabilidades originales aprobadas.
    # Orden: puntual, tardío, pendiente.
    probabilidades_pago = {
        "comprometido": [0.85, 0.10, 0.05],
        "perdida_gradual": [0.50, 0.35, 0.15],
        "dificultades_economicas_horarias": [0.25, 0.50, 0.25],
        "riesgo_creciente": [0.10, 0.35, 0.55]
    }

    # Ajustes según el comportamiento del mes anterior.
    ajustes_pago = {
        "puntual": [0.05, -0.03, -0.02],
        "tardio": [-0.03, 0.02, 0.01],
        "pendiente": [-0.05, 0.02, 0.03]
    }

    periodos_extension = [
        (8, 2026),
        (9, 2026),
        (10, 2026),
        (11, 2026)
    ]

    # A. VALIDAR Y PREPARAR LOS PAGOS DE JULIO

    pagos_julio = df_pagos_julio.copy()

    if len(pagos_julio) != len(df_alumnos):
        raise ValueError(
            "La cantidad de pagos de julio no coincide "
            "con la cantidad de alumnos."
        )

    if pagos_julio["id_alumno"].duplicated().any():
        raise ValueError(
            "Hay alumnos con pagos duplicados en julio."
        )

    if set(pagos_julio["id_alumno"]) != set(df_alumnos["id_alumno"]):
        raise ValueError(
            "Los pagos de julio no corresponden exactamente "
            "a los alumnos registrados."
        )

    if not pagos_julio["estado"].isin(
        ["pagado", "pendiente"]
    ).all():
        raise ValueError(
            "Hay estados de pago inválidos en julio."
        )

    pagos_julio["fecha_vencimiento"] = pd.to_datetime(
        pagos_julio["fecha_vencimiento"],
        errors="coerce"
    )

    pagos_julio["fecha_pago"] = pd.to_datetime(
        pagos_julio["fecha_pago"],
        errors="coerce"
    )

    if pagos_julio["fecha_vencimiento"].isna().any():
        raise ValueError(
            "Hay fechas de vencimiento inválidas en julio."
        )

    if (
        pagos_julio["estado"].eq("pendiente")
        & pagos_julio["fecha_pago"].notna()
    ).any():
        raise ValueError(
            "Hay pagos pendientes que tienen fecha de pago."
        )

    if (
        pagos_julio["estado"].eq("pagado")
        & pagos_julio["fecha_pago"].isna()
    ).any():
        raise ValueError(
            "Hay pagos realizados sin fecha de pago."
        )

    # Recuperar el comportamiento de julio.
    comportamiento_por_alumno = {}

    for fila in pagos_julio.itertuples(index=False):

        if fila.estado == "pendiente":
            comportamiento = "pendiente"

        elif fila.fecha_pago <= fila.fecha_vencimiento:
            comportamiento = "puntual"

        else:
            comportamiento = "tardio"

        comportamiento_por_alumno[
            fila.id_alumno
        ] = comportamiento

    # B. GENERAR LOS CUATRO NUEVOS PERÍODOS

    registros_pagos = []

    for alumno in df_alumnos.itertuples(index=False):

        id_alumno = alumno.id_alumno
        perfil = perfil_por_alumno[id_alumno]

        comportamiento_anterior = (
            comportamiento_por_alumno[id_alumno]
        )

        for mes, anio in periodos_extension:

            # Siempre partir de las probabilidades originales.
            probabilidades_mes = np.array(
                probabilidades_pago[perfil],
                dtype=float
            )

            # Aplicar solamente el ajuste del mes anterior.
            probabilidades_mes += np.array(
                ajustes_pago[comportamiento_anterior],
                dtype=float
            )

            # Validar probabilidades.
            if (
                np.any(probabilidades_mes < 0)
                or np.any(probabilidades_mes > 1)
                or not np.isclose(probabilidades_mes.sum(), 1.0)
            ):
                raise ValueError(
                    f"Probabilidades inválidas para el alumno "
                    f"{id_alumno}, período {mes:02d}-{anio}."
                )

            # Seleccionar comportamiento.
            comportamiento = rng_pagos.choice(
                ["puntual", "tardio", "pendiente"],
                p=probabilidades_mes
            )

            fecha_vencimiento = pd.Timestamp(
                year=anio,
                month=mes,
                day=10
            )

            ultimo_dia = (
                fecha_vencimiento
                + pd.offsets.MonthEnd(0)
            ).day

            fecha_pago = None

            if comportamiento == "puntual":

                dia_pago = int(
                    rng_pagos.integers(1, 11)
                )

                fecha_pago = pd.Timestamp(
                    year=anio,
                    month=mes,
                    day=dia_pago
                )

                estado = "pagado"

            elif comportamiento == "tardio":

                tipo_demora = rng_pagos.choice([
                    "leve",
                    "moderada",
                    "elevada"
                ])

                if tipo_demora == "leve":
                    dia_minimo = 11
                    dia_maximo = 15

                elif tipo_demora == "moderada":
                    dia_minimo = 16
                    dia_maximo = 20

                else:
                    dia_minimo = 21
                    dia_maximo = ultimo_dia

                dia_pago = int(
                    rng_pagos.integers(
                        dia_minimo,
                        dia_maximo + 1
                    )
                )

                fecha_pago = pd.Timestamp(
                    year=anio,
                    month=mes,
                    day=dia_pago
                )

                estado = "pagado"

            else:

                estado = "pendiente"

            registros_pagos.append({
                "id_alumno": id_alumno,
                "periodo": f"{mes:02d}-{anio}",
                "fecha_vencimiento": fecha_vencimiento.strftime(
                    "%d-%m-%Y"
                ),
                "fecha_pago": (
                    fecha_pago.strftime("%d-%m-%Y")
                    if fecha_pago is not None
                    else None
                ),
                "estado": estado
            })

            # El comportamiento de este mes influye
            # en las probabilidades del siguiente.
            if estado == "pendiente":
                comportamiento_anterior = "pendiente"

            elif fecha_pago <= fecha_vencimiento:
                comportamiento_anterior = "puntual"

            else:
                comportamiento_anterior = "tardio"

    df_pagos = pd.DataFrame(
        registros_pagos,
        columns=[
            "id_alumno",
            "periodo",
            "fecha_vencimiento",
            "fecha_pago",
            "estado"
        ]
    )

    # C. VALIDACIONES GENERALES

    if len(df_pagos) != 20000:
        raise ValueError(
            f"Se esperaban 20000 pagos y se generaron {len(df_pagos)}."
        )

    if df_pagos["id_alumno"].nunique() != 5000:
        raise ValueError(
            "La cantidad de alumnos en los pagos no es correcta."
        )

    if not df_pagos["id_alumno"].isin(
        df_alumnos["id_alumno"]
    ).all():
        raise ValueError(
            "Hay pagos asociados a alumnos inexistentes."
        )

    if not (
        df_pagos.groupby("id_alumno").size() == 4
    ).all():
        raise ValueError(
            "No todos los alumnos tienen cuatro pagos."
        )

    if df_pagos.duplicated(
        subset=["id_alumno", "periodo"]
    ).any():
        raise ValueError(
            "Hay períodos duplicados para un mismo alumno."
        )

    periodos_esperados = {
        "08-2026",
        "09-2026",
        "10-2026",
        "11-2026"
    }

    if set(df_pagos["periodo"].unique()) != periodos_esperados:
        raise ValueError(
            "Los períodos generados no son los esperados."
        )

    if not (
        df_pagos["periodo"].value_counts() == 5000
    ).all():
        raise ValueError(
            "Algún período no contiene 5000 registros."
        )

    if not df_pagos["estado"].isin(
        ["pagado", "pendiente"]
    ).all():
        raise ValueError(
            "Se encontraron estados de pago inválidos."
        )

    # D. VALIDAR FECHAS

    fechas_vencimiento = pd.to_datetime(
        df_pagos["fecha_vencimiento"],
        format="%d-%m-%Y"
    )

    fechas_pago = pd.to_datetime(
        df_pagos["fecha_pago"],
        format="%d-%m-%Y",
        errors="coerce"
    )

    if not (fechas_vencimiento.dt.day == 10).all():
        raise ValueError(
            "Hay vencimientos que no corresponden al día 10."
        )

    pendientes = df_pagos["estado"] == "pendiente"
    pagados = df_pagos["estado"] == "pagado"

    if not fechas_pago[pendientes].isna().all():
        raise ValueError(
            "Hay pagos pendientes con fecha de pago."
        )

    if not fechas_pago[pagados].notna().all():
        raise ValueError(
            "Hay pagos realizados sin fecha de pago."
        )

    for indice, fila in df_pagos.iterrows():

        mes, anio = map(
            int,
            fila["periodo"].split("-")
        )

        vencimiento = fechas_vencimiento.loc[indice]

        if (
            vencimiento.month != mes
            or vencimiento.year != anio
        ):
            raise ValueError(
                "Una fecha de vencimiento no coincide con su período."
            )

        if fila["estado"] == "pendiente":
            continue

        fecha = fechas_pago.loc[indice]

        if (
            fecha.month != mes
            or fecha.year != anio
        ):
            raise ValueError(
                "Una fecha de pago no coincide con su período."
            )

        if fecha <= vencimiento:

            if not 1 <= fecha.day <= 10:
                raise ValueError(
                    "Se encontró un pago puntual fuera de término."
                )

        elif not 11 <= fecha.day <= (
            vencimiento + pd.offsets.MonthEnd(0)
        ).day:
            raise ValueError(
                "Se encontró una fecha de pago tardío inválida."
            )

    # E. GUARDAR CSV

    RUTA_SALIDA_PAGOS.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df_pagos.to_csv(
        RUTA_SALIDA_PAGOS,
        index=False,
        encoding="utf-8"
    )

    # F. RESUMEN

    print("\nRESUMEN DE PAGOS GENERADOS")
    print("=" * 45)

    print("Total de registros:", len(df_pagos))
    print("Alumnos:", df_pagos["id_alumno"].nunique())

    print("\nDistribución de estados:")
    print(df_pagos["estado"].value_counts())

    print("\nRegistros por período:")
    print(
        df_pagos["periodo"].value_counts().sort_index()
    )

    print("\nValidaciones de pagos superadas.")

    print(
        f"Archivo guardado en: {RUTA_SALIDA_PAGOS}"
    )

    return df_pagos


# EJECUTAR GENERACIÓN DE PAGOS

df_pagos_extension = generar_pagos_extension(
    df_alumnos,
    df_pagos_julio,
    perfil_por_alumno
)

# 13. CONTROL PREVIO A LA CARGA EN POSTGRESQL

print("\nCONTROL PREVIO A LA CARGA")
print("=" * 65)

# A. Verificar duplicados dentro del CSV

duplicados_csv = df_asistencias_extension.duplicated(
    subset=["id_alumno", "fecha"]
).sum()

print(f"\nDuplicados dentro del CSV: {duplicados_csv}")


# B. Verificar registros existentes en PostgreSQL
# dentro del período de extensión.

consulta_existentes = text("""
    SELECT COUNT(*)
    FROM asistencias
    WHERE fecha >= :fecha_inicio
      AND fecha <= :fecha_corte
""")

with engine.connect() as conexion:
    registros_existentes = conexion.execute(
        consulta_existentes,
        {
            "fecha_inicio": FECHA_INICIO.date(),
            "fecha_corte": FECHA_CORTE.date()
        }
    ).scalar()

print(
    "\nRegistros existentes en PostgreSQL "
    f"entre {FECHA_INICIO.strftime('%d-%m-%Y')} "
    f"y {FECHA_CORTE.strftime('%d-%m-%Y')}: "
    f"{registros_existentes}"
)


# C. Verificar que todos los alumnos existan

alumnos_validos = set(df_alumnos["id_alumno"])

alumnos_csv = set(df_asistencias_extension["id_alumno"])

alumnos_inexistentes = alumnos_csv - alumnos_validos

print(
    f"\nAlumnos inexistentes en PostgreSQL: "
    f"{len(alumnos_inexistentes)}"
)


# D. Resultado general

if (
    duplicados_csv == 0
    and registros_existentes == 0
    and len(alumnos_inexistentes) == 0
):
    print("\nCONTROL SUPERADO.")
    print("Las asistencias están listas para continuar con")
    print("la preparación de la carga.")
else:
    print("\nCONTROL NO SUPERADO.")
    print("Es necesario revisar los resultados antes de cargar.")


# 14. PREPARAR Y VALIDAR LOS DATOS PARA POSTGRESQL

def preparar_datos_para_postgresql(
    df_asistencias,
    df_pagos,
    df_alumnos
):

    asistencias = df_asistencias.copy()
    pagos = df_pagos.copy()

    # A. PREPARAR ASISTENCIAS

    # Convertir DD-MM-YYYY a fechas reales.
    asistencias["fecha"] = pd.to_datetime(
        asistencias["fecha"],
        format="%d-%m-%Y",
        errors="raise"
    ).dt.date

    # B. PREPARAR PAGOS

    # Convertir MM-YYYY al primer día del mes.
    pagos["periodo"] = pd.to_datetime(
        pagos["periodo"],
        format="%m-%Y",
        errors="raise"
    ).dt.date

    # Convertir DD-MM-YYYY a fechas reales.
    pagos["fecha_vencimiento"] = pd.to_datetime(
        pagos["fecha_vencimiento"],
        format="%d-%m-%Y",
        errors="raise"
    ).dt.date

    # Conservar los valores vacíos como NULL.
    fechas_pago_originales = pagos["fecha_pago"].copy()

    fechas_pago_convertidas = pd.to_datetime(
        fechas_pago_originales,
        format="%d-%m-%Y",
        errors="coerce"
    )

    # Evitar que una fecha incorrecta se interprete
    # silenciosamente como un pago pendiente.
    fechas_invalidas = (
        fechas_pago_originales.notna()
        & fechas_pago_convertidas.isna()
    )

    if fechas_invalidas.any():
        raise ValueError(
            "Hay fechas de pago no vacías que no se pudieron convertir."
        )

    pagos["fecha_pago"] = fechas_pago_convertidas.dt.date

    # C. VALIDAR CANTIDADES

    if asistencias.empty:
        raise ValueError(
            "No se generaron registros de asistencia."
        )

    if len(pagos) != 20000:
        raise ValueError(
            f"Cantidad inesperada de pagos: {len(pagos)}"
        )

    # D. VALIDAR IDENTIFICADORES

    alumnos_validos = set(df_alumnos["id_alumno"])

    if not asistencias["id_alumno"].isin(alumnos_validos).all():
        raise ValueError(
            "Hay asistencias asociadas a alumnos inexistentes."
        )

    if not pagos["id_alumno"].isin(alumnos_validos).all():
        raise ValueError(
            "Hay pagos asociados a alumnos inexistentes."
        )

    # E. VALIDAR DUPLICADOS

    if asistencias.duplicated(
        subset=["id_alumno", "fecha"]
    ).any():
        raise ValueError(
            "Hay asistencias duplicadas."
        )

    if pagos.duplicated(
        subset=["id_alumno", "periodo"]
    ).any():
        raise ValueError(
            "Hay pagos duplicados."
        )

    # F. VALIDAR ESTADOS

    if not asistencias["estado"].isin(
        ["presente", "ausente"]
    ).all():
        raise ValueError(
            "Hay estados de asistencia no permitidos."
        )

    if not pagos["estado"].isin(
        ["pagado", "pendiente"]
    ).all():
        raise ValueError(
            "Hay estados de pago no permitidos."
        )

    # G. VALIDAR REGLAS DE PAGOS

    if not (pagos["periodo"].apply(lambda x: x.day) == 1).all():
        raise ValueError(
            "Los períodos de pago deben corresponder al día 1."
        )

    if not (
        pagos["fecha_vencimiento"].apply(lambda x: x.day) == 10
    ).all():
        raise ValueError(
            "Los vencimientos deben corresponder al día 10."
        )

    if not (
        pagos["periodo"].apply(lambda x: (x.month, x.year))
        ==
        pagos["fecha_vencimiento"].apply(lambda x: (x.month, x.year))
    ).all():
        raise ValueError(
            "Hay vencimientos que no coinciden con su período."
        )

    pendientes = pagos["estado"] == "pendiente"
    pagados = pagos["estado"] == "pagado"

    if pagos.loc[pendientes, "fecha_pago"].notna().any():
        raise ValueError(
            "Hay pagos pendientes con fecha de pago."
        )

    if pagos.loc[pagados, "fecha_pago"].isna().any():
        raise ValueError(
            "Hay pagos realizados sin fecha de pago."
        )

    if not (
        pagos.loc[pagados, "periodo"].apply(lambda x: (x.month, x.year))
        ==
        pagos.loc[pagados, "fecha_pago"].apply(lambda x: (x.month, x.year))
    ).all():
        raise ValueError(
            "Hay fechas de pago que no coinciden con su período."
        )

    # H. VALIDAR PERÍODOS ESPERADOS

    periodos_esperados = {
        (2026, 8),
        (2026, 9),
        (2026, 10),
        (2026, 11)
    }

    periodos_obtenidos = {
        (fecha.year, fecha.month)
        for fecha in pagos["periodo"]
    }

    if periodos_obtenidos != periodos_esperados:
        raise ValueError(
            "Los períodos de pago no son los esperados."
        )

    # Mantener únicamente las columnas de las tablas.
    asistencias = asistencias[
        ["id_alumno", "fecha", "estado"]
    ]

    pagos = pagos[
        [
            "id_alumno",
            "periodo",
            "fecha_vencimiento",
            "fecha_pago",
            "estado"
        ]
    ]

    print("\nPREPARACIÓN PARA POSTGRESQL")
    print("=" * 50)
    print("Fechas convertidas correctamente.")
    print("Valores vacíos de fecha_pago conservados como NULL.")
    print(f"Asistencias preparadas: {len(asistencias)}")
    print(f"Pagos preparados: {len(pagos)}")
    print("Validaciones superadas.")

    return asistencias, pagos


# 15. CONTROL PREVIO Y CARGA TRANSACCIONAL

def cargar_extension_postgresql(
    df_asistencias,
    df_pagos,
    df_alumnos
):

    asistencias, pagos = preparar_datos_para_postgresql(
        df_asistencias,
        df_pagos,
        df_alumnos
    )

    # A. COMPROBAR QUE NO EXISTAN REGISTROS PREVIOS

    with engine.connect() as conexion:

        asistencias_existentes = conexion.execute(
            text("""
                SELECT COUNT(*)
                FROM public.asistencias
                WHERE fecha >= '2026-08-01'
                  AND fecha < '2026-12-01'
            """)
        ).scalar_one()

        pagos_existentes = conexion.execute(
            text("""
                SELECT COUNT(*)
                FROM public.pagos
                WHERE periodo >= '2026-08-01'
                  AND periodo < '2026-12-01'
            """)
        ).scalar_one()

    print("\nCONTROL DE REGISTROS EXISTENTES")
    print("=" * 50)
    print("Asistencias existentes:", asistencias_existentes)
    print("Pagos existentes:", pagos_existentes)

    if asistencias_existentes != 0:
        raise ValueError(
            "Ya existen asistencias en el período de extensión. "
            "Se cancela la carga."
        )

    if pagos_existentes != 0:
        raise ValueError(
            "Ya existen pagos en el período de extensión. "
            "Se cancela la carga."
        )

    # B. INSERTAR AMBAS TABLAS EN UNA TRANSACCIÓN

    print("\nIniciando carga transaccional...")

    with engine.begin() as conexion:

        asistencias.to_sql(
            name="asistencias",
            con=conexion,
            schema="public",
            if_exists="append",
            index=False,
            chunksize=1000
        )

        pagos.to_sql(
            name="pagos",
            con=conexion,
            schema="public",
            if_exists="append",
            index=False,
            chunksize=1000
        )

        # C. COMPROBAR RESULTADOS ANTES DEL COMMIT

        asistencias_insertadas = conexion.execute(
            text("""
                SELECT COUNT(*)
                FROM public.asistencias
                WHERE fecha >= '2026-08-01'
                  AND fecha < '2026-12-01'
            """)
        ).scalar_one()

        pagos_insertados = conexion.execute(
            text("""
                SELECT COUNT(*)
                FROM public.pagos
                WHERE periodo >= '2026-08-01'
                  AND periodo < '2026-12-01'
            """)
        ).scalar_one()

        if asistencias_insertadas != len(asistencias):
            raise ValueError(
                "La cantidad de asistencias insertadas no coincide."
            )

        if pagos_insertados != len(pagos):
            raise ValueError(
                "La cantidad de pagos insertados no coincide."
            )

    # Al salir correctamente del bloque, SQLAlchemy confirma
    # la transacción. Si ocurre un error, la revierte.

    print("\nCARGA COMPLETADA")
    print("=" * 50)
    print("Asistencias insertadas:", asistencias_insertadas)
    print("Pagos insertados:", pagos_insertados)
    print("Transacción confirmada correctamente.")


# 16. CONTROL DE EJECUCIÓN

# Mantener False durante la revisión.
# Cambiar a True solamente cuando aprobemos la carga.

EJECUTAR_CARGA = False

if EJECUTAR_CARGA:

    cargar_extension_postgresql(
        df_asistencias_extension,
        df_pagos_extension,
        df_alumnos
    )
else:
    print("\nCarga a PostgreSQL desactivada.")
    print("Los CSV están preparados, pero la base no fue modificada.")