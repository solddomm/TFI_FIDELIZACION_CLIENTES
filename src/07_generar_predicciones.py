
from pathlib import Path
import os

import numpy as np
import pandas as pd
import joblib

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# 1. CONFIGURACIÓN GENERAL

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_MODELO = BASE_DIR / "models" / "modelo_fidelizacion.joblib"

FECHA_CORTE = pd.Timestamp("2026-11-30")

INICIO_HISTORIAL = pd.Timestamp("2026-10-02")

INICIO_OCTUBRE = pd.Timestamp("2026-10-02")
FIN_OCTUBRE = pd.Timestamp("2026-10-31")

INICIO_NOVIEMBRE = pd.Timestamp("2026-11-01")

PERIODO_PAGO = pd.Timestamp("2026-11-01")

# Primera ejecución: False para validar sin insertar.
# Cambiar a True solamente después de revisar los resultados.
EJECUTAR_CARGA = True

# 2. CONEXIÓN CON POSTGRESQL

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
        f"Faltan variables en .env: {VARIABLES_FALTANTES}"
    )

URL_CONEXION = URL.create(
    drivername="postgresql+psycopg2",
    username=POSTGRES_USER,
    password=POSTGRES_PASSWORD,
    host=POSTGRES_HOST,
    port=int(POSTGRES_PORT),
    database=POSTGRES_DB
)

engine = create_engine(URL_CONEXION)


# 3. CARGAR MODELO Y OBJETOS DE PROCESAMIENTO

if not RUTA_MODELO.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo: {RUTA_MODELO}"
    )

artefactos = joblib.load(RUTA_MODELO)

modelo = artefactos["modelo"]
escalador = artefactos["escalador"]
codificador = artefactos["codificador"]
medianas = artefactos["medianas"]

columnas_escalado = artefactos["columnas_escalado"]
columnas_modelado = artefactos["columnas_modelado"]
umbral = artefactos["umbral"]

print("MODELO CARGADO CORRECTAMENTE")
print("=" * 60)
print("Modelo:", type(modelo).__name__)
print("Umbral:", umbral)
print("Columnas esperadas:", len(columnas_modelado))


# 4. LEER DATOS DE POSTGRESQL

with engine.connect() as conexion:

    alumnos = pd.read_sql_query(
        text("""
            SELECT
                a.id_alumno,
                a.nombre_alumno,
                a.antiguedad_meses,
                d.nombre_disciplina
            FROM alumnos a
            INNER JOIN disciplinas d
                ON a.id_disciplina = d.id_disciplina
            ORDER BY a.id_alumno
        """),
        conexion
    )

    asistencias = pd.read_sql_query(
        text("""
            SELECT
                id_alumno,
                fecha,
                estado
            FROM asistencias
            WHERE fecha BETWEEN :inicio AND :fin
        """),
        conexion,
        params={
            "inicio": INICIO_HISTORIAL.date(),
            "fin": FECHA_CORTE.date()
        }
    )

    pagos = pd.read_sql_query(
        text("""
            SELECT
                id_alumno,
                periodo,
                fecha_vencimiento,
                fecha_pago,
                estado
            FROM pagos
            WHERE periodo = :periodo
        """),
        conexion,
        params={
            "periodo": PERIODO_PAGO.date()
        }
    )

print("\nDATOS LEÍDOS")
print("=" * 60)
print("Alumnos:", len(alumnos))
print("Asistencias:", len(asistencias))
print("Pagos de noviembre:", len(pagos))


# 5. VALIDAR DATOS LEÍDOS

if len(alumnos) != 5000:
    raise ValueError(
        f"Se esperaban 5000 alumnos y se encontraron {len(alumnos)}."
    )

if alumnos["id_alumno"].duplicated().any():
    raise ValueError("Existen alumnos duplicados.")

if alumnos["nombre_disciplina"].isna().any():
    raise ValueError("Hay alumnos sin disciplina asociada.")

if len(pagos) != 5000:
    raise ValueError(
        f"Se esperaban 5000 pagos de noviembre y se encontraron {len(pagos)}."
    )

if pagos["id_alumno"].duplicated().any():
    raise ValueError("Hay pagos duplicados para noviembre.")

if set(alumnos["id_alumno"]) != set(pagos["id_alumno"]):
    raise ValueError(
        "Los alumnos y los pagos de noviembre no coinciden."
    )

if not set(asistencias["estado"].unique()).issubset(
    {"presente", "ausente"}
):
    raise ValueError("Se encontraron estados de asistencia inválidos.")

if not set(pagos["estado"].unique()).issubset(
    {"pagado", "pendiente"}
):
    raise ValueError("Se encontraron estados de pago inválidos.")

print("\nVALIDACIONES INICIALES SUPERADAS")


# 6. PREPARAR FECHAS

asistencias["fecha"] = pd.to_datetime(asistencias["fecha"])

pagos["periodo"] = pd.to_datetime(pagos["periodo"])
pagos["fecha_vencimiento"] = pd.to_datetime(
    pagos["fecha_vencimiento"]
)
pagos["fecha_pago"] = pd.to_datetime(
    pagos["fecha_pago"]
)


# 7. CALCULAR VARIABLES DE ASISTENCIA

# Asistencias del período completo:
# 02-10-2026 al 30-11-2026.

presentes = asistencias[
    asistencias["estado"] == "presente"
].copy()

ausentes = asistencias[
    asistencias["estado"] == "ausente"
].copy()

# Cantidad de asistencias presentes.

conteo_presentes = (
    presentes.groupby("id_alumno")
    .size()
    .rename("asistencias_60_dias")
)

# Cantidad de inasistencias.

conteo_ausentes = (
    ausentes.groupby("id_alumno")
    .size()
    .rename("inasistencias_60_dias")
)

# Última asistencia registrada.

ultima_asistencia = (
    presentes.groupby("id_alumno")["fecha"]
    .max()
    .rename("ultima_asistencia")
)

# Integrar resultados.

df_features = alumnos.copy()

df_features = df_features.merge(
    conteo_presentes,
    on="id_alumno",
    how="left"
)

df_features = df_features.merge(
    conteo_ausentes,
    on="id_alumno",
    how="left"
)

df_features = df_features.merge(
    ultima_asistencia,
    on="id_alumno",
    how="left"
)

df_features["asistencias_60_dias"] = (
    df_features["asistencias_60_dias"].fillna(0)
)

# Si no hubo asistencias durante los 60 días,
# se asignan 60 días de inactividad.

df_features["dias_inactividad"] = (
    FECHA_CORTE - df_features["ultima_asistencia"]
).dt.days

df_features["dias_inactividad"] = (
    df_features["dias_inactividad"].fillna(60)
)


# 8. CALCULAR VARIACIÓN DE ASISTENCIA

# Octubre: 02 al 31.
# Noviembre: 01 al 30.

presentes_octubre = presentes[
    presentes["fecha"].between(
        INICIO_OCTUBRE,
        FIN_OCTUBRE
    )
]

presentes_noviembre = presentes[
    presentes["fecha"].between(
        INICIO_NOVIEMBRE,
        FECHA_CORTE
    )
]

conteo_octubre = (
    presentes_octubre.groupby("id_alumno")
    .size()
    .rename("asistencias_octubre")
)

conteo_noviembre = (
    presentes_noviembre.groupby("id_alumno")
    .size()
    .rename("asistencias_noviembre")
)

df_features = df_features.merge(
    conteo_octubre,
    on="id_alumno",
    how="left"
)

df_features = df_features.merge(
    conteo_noviembre,
    on="id_alumno",
    how="left"
)

df_features[
    ["asistencias_octubre", "asistencias_noviembre"]
] = df_features[
    ["asistencias_octubre", "asistencias_noviembre"]
].fillna(0)

df_features["variacion_asistencia"] = np.where(
    df_features["asistencias_octubre"] == 0,
    np.where(
        df_features["asistencias_noviembre"] == 0,
        0,
        np.nan
    ),
    (
        (
            df_features["asistencias_noviembre"]
            - df_features["asistencias_octubre"]
        )
        / df_features["asistencias_octubre"]
    ) * 100
)

df_features["variacion_asistencia"] = (
    df_features["variacion_asistencia"].round(2)
)


# 9. TRATAR INASISTENCIAS SEGÚN DISCIPLINA

disciplinas_flexibles = (
    df_features["nombre_disciplina"]
    .str.strip()
    .str.lower()
    .isin(["gimnasio", "boxeo"])
)

df_features.loc[
    disciplinas_flexibles,
    "inasistencias_60_dias"
] = np.nan

df_features["inasistencias_60_dias"] = (
    df_features["inasistencias_60_dias"].fillna(
        df_features["inasistencias_60_dias"].where(
            disciplinas_flexibles
        )
    )
)

# Para disciplinas programadas, si no hay ausencias,
# el valor correcto es cero.

df_features.loc[
    ~disciplinas_flexibles,
    "inasistencias_60_dias"
] = df_features.loc[
    ~disciplinas_flexibles,
    "inasistencias_60_dias"
].fillna(0)


# 10. CALCULAR DEMORA DEL PAGO DE NOVIEMBRE

df_features = df_features.merge(
    pagos[
        [
            "id_alumno",
            "fecha_vencimiento",
            "fecha_pago",
            "estado"
        ]
    ],
    on="id_alumno",
    how="left"
)

df_features["demora_pago_dias"] = 0

pago_pendiente = df_features["estado"] == "pendiente"

pago_pagado_tarde = (
    (df_features["estado"] == "pagado")
    & (
        df_features["fecha_pago"]
        > df_features["fecha_vencimiento"]
    )
)

df_features.loc[
    pago_pendiente,
    "demora_pago_dias"
] = (
    FECHA_CORTE - df_features.loc[
        pago_pendiente,
        "fecha_vencimiento"
    ]
).dt.days

df_features.loc[
    pago_pagado_tarde,
    "demora_pago_dias"
] = (
    df_features.loc[
        pago_pagado_tarde,
        "fecha_pago"
    ]
    - df_features.loc[
        pago_pagado_tarde,
        "fecha_vencimiento"
    ]
).dt.days

df_features["demora_pago_dias"] = (
    df_features["demora_pago_dias"].clip(lower=0)
)


# 11. SELECCIONAR LAS SIETE VARIABLES PREDICTORAS

columnas_predictoras = [
    "dias_inactividad",
    "asistencias_60_dias",
    "variacion_asistencia",
    "inasistencias_60_dias",
    "demora_pago_dias",
    "nombre_disciplina",
    "antiguedad_meses"
]

X = df_features[columnas_predictoras].copy()

X = X.rename(
    columns={
        "nombre_disciplina": "tipo_disciplina"
    }
)


# 12. CREAR INDICADORES DE VALORES FALTANTES

X["variacion_asistencia_faltante"] = (
    X["variacion_asistencia"].isna().astype(int)
)

X["inasistencias_60_dias_faltante"] = (
    X["inasistencias_60_dias"].isna().astype(int)
)


# 13. IMPUTAR CON LAS MEDIANAS DEL ENTRENAMIENTO

for columna in [
    "variacion_asistencia",
    "inasistencias_60_dias"
]:

    X[columna] = X[columna].fillna(
        medianas[columna]
    )


# 14. CODIFICAR DISCIPLINAS

disciplinas_codificadas = codificador.transform(
    X[["tipo_disciplina"]]
)

nombres_disciplinas = (
    codificador.get_feature_names_out(
        ["tipo_disciplina"]
    )
)

df_disciplinas = pd.DataFrame(
    disciplinas_codificadas,
    columns=nombres_disciplinas,
    index=X.index
)

X = X.drop(columns=["tipo_disciplina"])

X = pd.concat(
    [X, df_disciplinas],
    axis=1
)


# 15. ORDENAR LAS 17 COLUMNAS DEL MODELO

columnas_faltantes = [
    columna
    for columna in columnas_modelado
    if columna not in X.columns
]

if columnas_faltantes:
    raise ValueError(
        f"Faltan columnas requeridas por el modelo: {columnas_faltantes}"
    )

X = X[columnas_modelado].copy()

if X.shape[1] != modelo.n_features_in_:
    raise ValueError(
        "La cantidad de variables no coincide con el modelo."
    )

if X.isna().any().any():
    raise ValueError(
        "Quedaron valores faltantes en las variables del modelo."
    )

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError(
        "Se encontraron valores infinitos o no numéricos."
    )


# 16. APLICAR EL ESCALADOR GUARDADO

X[columnas_escalado] = escalador.transform(
    X[columnas_escalado]
)

print("\nPREPARACIÓN DE VARIABLES COMPLETADA")
print("=" * 60)
print("Alumnos:", len(X))
print("Variables:", X.shape[1])
print("Valores faltantes:", X.isna().sum().sum())


# 17. GENERAR PROBABILIDADES DE ABANDONO

probabilidades = modelo.predict_proba(X)[:, 1]

df_resultados = pd.DataFrame({
    "id_alumno": df_features["id_alumno"],
    "probabilidad_abandono": probabilidades
})

df_resultados["nivel_riesgo"] = np.select(
    [
        df_resultados["probabilidad_abandono"] < 0.35,
        df_resultados["probabilidad_abandono"] < 0.65
    ],
    [
        "bajo",
        "medio"
    ],
    default="alto"
)

df_resultados["fecha_prediccion"] = FECHA_CORTE


# 18. RESUMEN DE PREDICCIONES

print("\nRESUMEN DE PREDICCIONES")
print("=" * 60)

print("Total de alumnos:", len(df_resultados))

print("\nDistribución de niveles de riesgo:")

print(
    df_resultados["nivel_riesgo"]
    .value_counts()
    .reindex(["bajo", "medio", "alto"], fill_value=0)
)

print("\nPorcentajes de riesgo:")

print(
    (
        df_resultados["nivel_riesgo"]
        .value_counts(normalize=True)
        .reindex(["bajo", "medio", "alto"], fill_value=0)
        * 100
    ).round(2)
)

print("\nPrimeras 10 predicciones:")

print(
    df_resultados.head(10).to_string(index=False)
)


# 19. CONTROL DE PREDICCIONES DUPLICADAS

with engine.connect() as conexion:

    predicciones_existentes = conexion.execute(
        text("""
            SELECT COUNT(*)
            FROM predicciones
            WHERE fecha_prediccion::date = :fecha
        """),
        {"fecha": FECHA_CORTE.date()}
    ).scalar_one()

if predicciones_existentes > 0:
    raise ValueError(
        f"Ya existen {predicciones_existentes} predicciones "
        "para el 30-11-2026. Se cancela para evitar duplicados."
    )

print("\nCONTROL DE DUPLICADOS SUPERADO")


# 20. CARGAR PREDICCIONES EN POSTGRESQL

if EJECUTAR_CARGA:

    datos_db = df_resultados[
        [
            "id_alumno",
            "probabilidad_abandono",
            "nivel_riesgo",
            "fecha_prediccion"
        ]
    ].copy()

    try:

        with engine.begin() as conexion:

            datos_db.to_sql(
                name="predicciones",
                con=conexion,
                if_exists="append",
                index=False,
                chunksize=1000
            )

            total_insertado = conexion.execute(
                text("""
                    SELECT COUNT(*)
                    FROM predicciones
                    WHERE fecha_prediccion::date = :fecha
                """),
                {"fecha": FECHA_CORTE.date()}
            ).scalar_one()

            if total_insertado != 5000:
                raise ValueError(
                    f"Se esperaban 5000 predicciones y se encontraron "
                    f"{total_insertado}."
                )

        print("\nCARGA COMPLETADA")
        print("=" * 60)
        print("Predicciones insertadas:", total_insertado)
        print("Transacción confirmada correctamente.")

    except Exception as error:
        raise RuntimeError(
            f"No se pudo completar la carga: {error}"
        ) from error

else:

    print("\nMODO DE VALIDACIÓN")
    print("=" * 60)
    print("No se insertaron registros en PostgreSQL.")
    print("Para realizar la carga, cambiar EJECUTAR_CARGA a True.")


# 21. FINALIZACIÓN

engine.dispose()

print("\nPROCESO FINALIZADO")