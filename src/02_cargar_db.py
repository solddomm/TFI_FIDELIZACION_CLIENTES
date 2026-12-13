
from pathlib import Path
import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# 1. CONFIGURACIÓN GENERAL

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_DISCIPLINAS = BASE_DIR / "data" / "raw" / "disciplinas.csv"
RUTA_ALUMNOS = BASE_DIR / "data" / "raw" / "alumnos.csv"
RUTA_ASISTENCIAS = BASE_DIR / "data" / "raw" / "asistencias.csv"
RUTA_PAGOS = BASE_DIR / "data" / "raw" / "pagos.csv"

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


# 2. CONEXIÓN CON POSTGRESQL

URL_CONEXION = URL.create(
    drivername="postgresql+psycopg2",
    username=POSTGRES_USER,
    password=POSTGRES_PASSWORD,
    host=POSTGRES_HOST,
    port=int(POSTGRES_PORT),
    database=POSTGRES_DB
)

engine = create_engine(URL_CONEXION)


# 3. PRUEBA DE CONEXIÓN

try:
    with engine.connect() as conexion:
        nombre_bd = conexion.execute(
            text("SELECT current_database()")
        ).scalar_one()

    print(f"Conexión exitosa con PostgreSQL: {nombre_bd}")

except Exception as error:
    raise ConnectionError(
        f"No se pudo conectar con PostgreSQL: {error}"
    ) from error


# 4. LECTURA Y VALIDACIÓN DE LOS CSV

def leer_csv(ruta, columnas_esperadas):

    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {ruta}"
        )

    df = pd.read_csv(ruta)

    if df.empty:
        raise ValueError(
            f"El archivo está vacío: {ruta.name}"
        )

    if list(df.columns) != columnas_esperadas:
        raise ValueError(
            f"Las columnas de {ruta.name} no coinciden. "
            f"Esperadas: {columnas_esperadas}. "
            f"Encontradas: {list(df.columns)}"
        )

    print(
        f"{ruta.name}: {len(df)} registros leídos correctamente."
    )

    return df


# 5. COLUMNAS ESPERADAS DE CADA CSV

COLUMNAS_DISCIPLINAS = [
    "id_disciplina",
    "nombre_disciplina",
    "modalidad"
]

COLUMNAS_ALUMNOS = [
    "id_alumno",
    "nombre_alumno",
    "id_disciplina",
    "antiguedad_meses"
]

COLUMNAS_ASISTENCIAS = [
    "id_asistencia",
    "id_alumno",
    "fecha",
    "estado"
]

COLUMNAS_PAGOS = [
    "id_pago",
    "id_alumno",
    "periodo",
    "fecha_vencimiento",
    "fecha_pago",
    "estado"
]


# 6. PREPARACIÓN DE LAS FECHAS

def preparar_fechas(df, columnas_fecha):

    for columna in columnas_fecha:

        if columna == "periodo":
            df[columna] = pd.to_datetime(
                df[columna],
                format="%m-%Y",
                errors="raise"
            ).dt.date

        else:
            df[columna] = pd.to_datetime(
                df[columna],
                format="%d-%m-%Y",
                errors="raise"
            ).dt.date

    return df


# 7. INSERTAR DATOS EN POSTGRESQL

def cargar_dataframe(df, nombre_tabla, conexion):

    df.to_sql(
        name=nombre_tabla,
        con=conexion,
        schema="public",
        if_exists="append",
        index=False,
        chunksize=1000
    )

    print(
        f"Tabla {nombre_tabla}: "
        f"{len(df)} registros insertados correctamente."
    )


# 8. VERIFICAR LA TABLA DE PREDICCIONES

def verificar_predicciones_vacia(conexion):

    cantidad = conexion.execute(
        text("SELECT COUNT(*) FROM public.predicciones")
    ).scalar_one()

    if cantidad > 0:
        raise ValueError(
            f"La tabla predicciones contiene {cantidad} registros. "
            "Se cancela la actualización para proteger esos datos."
        )

    print("Tabla predicciones vacía: verificación correcta.")


# 9. REEMPLAZAR LOS REGISTROS ANTERIORES

def limpiar_datos_anteriores(conexion):

    # Eliminar primero las tablas dependientes.
    conexion.execute(
        text("DELETE FROM public.asistencias")
    )

    conexion.execute(
        text("DELETE FROM public.pagos")
    )

    # Después eliminar alumnos y disciplinas.
    conexion.execute(
        text("DELETE FROM public.alumnos")
    )

    conexion.execute(
        text("DELETE FROM public.disciplinas")
    )

    print("Registros anteriores eliminados correctamente.")


# 10. SINCRONIZAR SECUENCIAS DE IDENTIFICADORES


def sincronizar_secuencias(conexion):

    consultas = [
        """
        SELECT setval(
            pg_get_serial_sequence(
                'public.asistencias',
                'id_asistencia'
            ),
            COALESCE(MAX(id_asistencia), 1),
            COUNT(*) > 0
        )
        FROM public.asistencias;
        """,
        """
        SELECT setval(
            pg_get_serial_sequence(
                'public.pagos',
                'id_pago'
            ),
            COALESCE(MAX(id_pago), 1),
            COUNT(*) > 0
        )
        FROM public.pagos;
        """
    ]

    for consulta in consultas:
        conexion.execute(text(consulta))

    print("Secuencias de asistencias y pagos sincronizadas.")



# 11. VERIFICAR LOS REGISTROS INSERTADOS

def verificar_carga(conexion, cantidades_esperadas):

    for tabla, cantidad_esperada in cantidades_esperadas.items():

        cantidad_real = conexion.execute(
            text(f"SELECT COUNT(*) FROM public.{tabla}")
        ).scalar_one()

        if cantidad_real != cantidad_esperada:
            raise ValueError(
                f"La tabla {tabla} debería tener "
                f"{cantidad_esperada} registros, "
                f"pero tiene {cantidad_real}."
            )

        print(
            f"Tabla {tabla}: {cantidad_real} registros verificados."
        )


# 12. PROCESO PRINCIPAL DE CARGA

def main():

    print("\nINICIANDO ACTUALIZACIÓN DE DATOS")
    print("=" * 45)

    # 1. Leer y validar los cuatro CSV.
    df_disciplinas = leer_csv(
        RUTA_DISCIPLINAS,
        COLUMNAS_DISCIPLINAS
    )

    df_alumnos = leer_csv(
        RUTA_ALUMNOS,
        COLUMNAS_ALUMNOS
    )

    df_asistencias = leer_csv(
        RUTA_ASISTENCIAS,
        COLUMNAS_ASISTENCIAS
    )

    df_pagos = leer_csv(
        RUTA_PAGOS,
        COLUMNAS_PAGOS
    )

    # 2. Preparar las fechas.
    df_asistencias = preparar_fechas(
        df_asistencias,
        ["fecha"]
    )

    df_pagos = preparar_fechas(
        df_pagos,
        ["periodo", "fecha_vencimiento", "fecha_pago"]
    )

    # 3. Registrar las cantidades esperadas.
    cantidades_esperadas = {
        "disciplinas": len(df_disciplinas),
        "alumnos": len(df_alumnos),
        "asistencias": len(df_asistencias),
        "pagos": len(df_pagos)
    }

    # 4. Actualizar PostgreSQL dentro de una única transacción.
    with engine.begin() as conexion:

        verificar_predicciones_vacia(conexion)

        limpiar_datos_anteriores(conexion)

        cargar_dataframe(
            df_disciplinas,
            "disciplinas",
            conexion
        )

        cargar_dataframe(
            df_alumnos,
            "alumnos",
            conexion
        )

        cargar_dataframe(
            df_asistencias,
            "asistencias",
            conexion
        )

        cargar_dataframe(
            df_pagos,
            "pagos",
            conexion
        )

        sincronizar_secuencias(conexion)

        verificar_carga(
            conexion,
            cantidades_esperadas
        )

    print("\nACTUALIZACIÓN FINALIZADA CORRECTAMENTE")
    print("=" * 45)


# 13. EJECUCIÓN DEL PROGRAMA

if __name__ == "__main__":
    main()
