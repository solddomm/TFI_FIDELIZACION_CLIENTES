from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# 1. CONFIGURACIÓN GENERAL

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_DATASET = BASE_DIR / "data" / "processed" / "dataset_entrenamiento.csv"


# 2. CARGA DEL DATASET

df = pd.read_csv(RUTA_DATASET)


# 3. COMPROBACIÓN INICIAL

print("DATASET CARGADO CORRECTAMENTE")
print("=" * 50)

print("Cantidad de registros:", df.shape[0])
print("Cantidad de columnas:", df.shape[1])

print("\nPrimeros cinco registros:")
print(df.head())

print("\nNombres de las columnas:")
print(df.columns.tolist())

# 4. ESTRUCTURA DEL DATASET

print("\nESTRUCTURA DEL DATASET")
print("=" * 50)

df.info()

print("\nCANTIDAD DE VALORES NO NULOS")
print("=" * 50)

print(df.count())

print("\nUSO DE MEMORIA")
print("=" * 50)

print(f"{df.memory_usage(deep=True).sum() / 1024:.2f} KB")

# 5. ESTADÍSTICAS DESCRIPTIVAS

print("\nESTADÍSTICAS DESCRIPTIVAS")
print("=" * 50)

print(df.describe())

# 6. ESTADÍSTICAS DE VARIABLES CATEGÓRICAS

print("\nESTADÍSTICAS DE VARIABLES CATEGÓRICAS")
print("=" * 50)

print(df[["tipo_disciplina"]].describe())

# 7. DISTRIBUCIÓN DE ALUMNOS POR DISCIPLINA

print("\nDISTRIBUCIÓN DE ALUMNOS POR DISCIPLINA")
print("=" * 50)

print(df["tipo_disciplina"].value_counts())

print("\nPORCENTAJES POR DISCIPLINA")
print("=" * 50)

print(
    (df["tipo_disciplina"].value_counts(normalize=True) * 100).round(2)
)

# 8. DISTRIBUCIÓN DE LA VARIABLE OBJETIVO

print("\nDISTRIBUCIÓN DE LA VARIABLE OBJETIVO")
print("=" * 50)

print(df["abandona"].value_counts().sort_index())

print("\nPORCENTAJES DE LA VARIABLE OBJETIVO")
print("=" * 50)

print(
    (df["abandona"].value_counts(normalize=True).sort_index() * 100).round(2)
)

# 9. ABANDONO POR DISCIPLINA

print("\nABANDONO POR DISCIPLINA")
print("=" * 50)

tabla_abandono = pd.crosstab(
    df["tipo_disciplina"],
    df["abandona"],
    margins=True
)

print(tabla_abandono)

print("\nPORCENTAJE DE ABANDONO POR DISCIPLINA")
print("=" * 50)

porcentaje_abandono = (
    pd.crosstab(
        df["tipo_disciplina"],
        df["abandona"],
        normalize="index"
    ) * 100
).round(2)

print(porcentaje_abandono)

# 10. GRÁFICO DE ABANDONO POR DISCIPLINA

plt.figure(figsize=(10, 6))

sns.barplot(
    data=df,
    x="tipo_disciplina",
    y="abandona",
    estimator="mean",
    errorbar=None
)

plt.title("Porcentaje de abandono por disciplina")
plt.xlabel("Disciplina")
plt.ylabel("Porcentaje de abandono")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# 11. ANÁLISIS DE DÍAS DE INACTIVIDAD

print("\nANÁLISIS DE DÍAS DE INACTIVIDAD")
print("=" * 50)

print(
    df.groupby("abandona")["dias_inactividad"]
    .describe()
)

# 12. GRÁFICO DE DÍAS DE INACTIVIDAD SEGÚN ABANDONO

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="abandona",
    y="dias_inactividad"
)

plt.title("Días de inactividad según abandono")
plt.xlabel("Abandona (0 = No, 1 = Sí)")
plt.ylabel("Días de inactividad")

plt.tight_layout()
plt.show()

# 13. ANÁLISIS DE ASISTENCIAS EN LOS ÚLTIMOS 60 DÍAS

print("\nANÁLISIS DE ASISTENCIAS EN LOS ÚLTIMOS 60 DÍAS")
print("=" * 50)

print(
    df.groupby("abandona")["asistencias_60_dias"]
    .describe()
)

# 14. GRÁFICO DE ASISTENCIAS SEGÚN ABANDONO

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="abandona",
    y="asistencias_60_dias"
)

plt.title("Asistencias en los últimos 60 días según abandono")
plt.xlabel("Abandona (0 = No, 1 = Sí)")
plt.ylabel("Cantidad de asistencias")

plt.tight_layout()
plt.show()

# 15. ANÁLISIS DE LA VARIACIÓN DE ASISTENCIA

print("\nANÁLISIS DE LA VARIACIÓN DE ASISTENCIA")
print("=" * 50)

print(
    df.groupby("abandona")["variacion_asistencia"]
    .describe()
)

# 16. REVISIÓN DE VALORES EXTREMOS EN LA VARIACIÓN

print("\nVALORES EXTREMOS DE VARIACIÓN DE ASISTENCIA")
print("=" * 50)

ids_extremos = df.nlargest(
    10,
    "variacion_asistencia"
)["id_alumno"]

asistencias = pd.read_csv(
    BASE_DIR / "data" / "raw" / "asistencias.csv"
)

asistencias["fecha"] = pd.to_datetime(
    asistencias["fecha"],
    format="%d-%m-%Y"
)

mayo = asistencias[
    (asistencias["estado"] == "presente") &
    (asistencias["fecha"].dt.month == 5)
].groupby("id_alumno").size()

junio = asistencias[
    (asistencias["estado"] == "presente") &
    (asistencias["fecha"].dt.month == 6)
].groupby("id_alumno").size()

revision = pd.DataFrame({
    "id_alumno": ids_extremos
})

revision["asistencias_mayo"] = (
    revision["id_alumno"].map(mayo).fillna(0).astype(int)
)

revision["asistencias_junio"] = (
    revision["id_alumno"].map(junio).fillna(0).astype(int)
)

revision = revision.merge(
    df[["id_alumno", "variacion_asistencia", "abandona"]],
    on="id_alumno"
)

print(revision.to_string(index=False))


# 17. DISTRIBUCIÓN DE LA VARIACIÓN DE ASISTENCIA

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="variacion_asistencia",
    bins=30,
    kde=True
)

plt.title("Distribución de la variación de asistencia")
plt.xlabel("Variación de asistencia (%)")
plt.ylabel("Cantidad de alumnos")

plt.tight_layout()
plt.show()

# 18. GRÁFICO DE VARIACIÓN DE ASISTENCIA SEGÚN ABANDONO

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="abandona",
    y="variacion_asistencia"
)

plt.title("Variación de asistencia según abandono")
plt.xlabel("Abandona (0 = No, 1 = Sí)")
plt.ylabel("Variación de asistencia (%)")

plt.tight_layout()
plt.show()

# 19. GRÁFICO AMPLIADO DE VARIACIÓN DE ASISTENCIA SEGÚN ABANDONO

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="abandona",
    y="variacion_asistencia"
)

plt.title("Variación de asistencia según abandono (vista ampliada)")
plt.xlabel("Abandona (0 = No, 1 = Sí)")
plt.ylabel("Variación de asistencia (%)")

plt.ylim(-100, 150)

plt.tight_layout()
plt.show()

# 20. ANÁLISIS Y GRÁFICO DE INASISTENCIAS SEGÚN ABANDONO

print("\nANÁLISIS DE INASISTENCIAS EN LOS ÚLTIMOS 60 DÍAS")
print("=" * 50)

print(
    df.groupby("abandona")["inasistencias_60_dias"]
    .describe()
)

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="abandona",
    y="inasistencias_60_dias"
)

plt.title("Inasistencias en los últimos 60 días según abandono")
plt.xlabel("Abandona (0 = No, 1 = Sí)")
plt.ylabel("Cantidad de inasistencias")

plt.tight_layout()
plt.show()

# 21. ANÁLISIS DE DEMORA DE PAGO

print("\nANÁLISIS DE DEMORA DE PAGO")
print("=" * 50)

print(
    df.groupby("abandona")["demora_pago_dias"]
    .describe()
)

# 22. GRÁFICO DE DEMORA DE PAGO SEGÚN ABANDONO

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="abandona",
    y="demora_pago_dias"
)

plt.title("Demora de pago según abandono")
plt.xlabel("Abandona (0 = No, 1 = Sí)")
plt.ylabel("Días de demora")

plt.tight_layout()
plt.show()

# 23. ANÁLISIS DE ANTIGÜEDAD DE LOS ALUMNOS

print("\nANÁLISIS DE ANTIGÜEDAD DE LOS ALUMNOS")
print("=" * 50)

print(
    df.groupby("abandona")["antiguedad_meses"]
    .describe()
)

# 24. GRÁFICO DE ANTIGÜEDAD SEGÚN ABANDONO

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="abandona",
    y="antiguedad_meses"
)

plt.title("Antigüedad de los alumnos según abandono")
plt.xlabel("Abandona (0 = No, 1 = Sí)")
plt.ylabel("Antigüedad (meses)")

plt.tight_layout()
plt.show()

# 25. MATRIZ DE CORRELACIÓN

columnas_correlacion = [
    "dias_inactividad",
    "asistencias_60_dias",
    "variacion_asistencia",
    "inasistencias_60_dias",
    "demora_pago_dias",
    "antiguedad_meses",
    "abandona"
]

matriz_correlacion = df[columnas_correlacion].corr()

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

print("\nMATRIZ DE CORRELACIÓN")
print("=" * 50)

print(matriz_correlacion.round(2))

# 26. MAPA DE CALOR DE LA MATRIZ DE CORRELACIÓN

plt.figure(figsize=(10, 8))

sns.heatmap(
    matriz_correlacion,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Matriz de correlación de las variables")
plt.tight_layout()
plt.show()

# 27. REVISIÓN DE VALORES FALTANTES POR DISCIPLINA

print("\nVALORES FALTANTES POR DISCIPLINA")
print("=" * 50)

print(
    df.groupby("tipo_disciplina")[
        ["variacion_asistencia", "inasistencias_60_dias"]
    ].apply(lambda grupo: grupo.isna().sum())
)