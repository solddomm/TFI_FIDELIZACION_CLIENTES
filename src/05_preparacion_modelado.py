from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

# 1. CONFIGURACIÓN GENERAL

# Ruta principal del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent

# Ruta del dataset preparado en la etapa 3
RUTA_DATASET = BASE_DIR / "data" / "processed" / "dataset_entrenamiento.csv"


# 2. CARGA DEL DATASET

df = pd.read_csv(RUTA_DATASET)

print("DATASET CARGADO CORRECTAMENTE")
print("=" * 50)

print(f"Cantidad de registros: {len(df)}")
print(f"Cantidad de columnas: {len(df.columns)}")

# 3. SEPARACIÓN DE VARIABLES

# Variable objetivo
y = df["abandona"]

# Variables predictoras
X = df.drop(columns=["id_alumno", "nombre_alumno", "abandona"])

print("\nSEPARACIÓN DE VARIABLES")
print("=" * 50)

print(f"Cantidad de filas en X: {X.shape[0]}")
print(f"Cantidad de columnas en X: {X.shape[1]}")
print(f"Cantidad de registros en y: {y.shape[0]}")

# 4. DIVISIÓN DEL DATASET

# Primera división: 70% entrenamiento y 30% temporal
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Segunda división: 15% validación y 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDIVISIÓN DEL DATASET")
print("=" * 50)

print(f"Entrenamiento: {len(X_train)} registros")
print(f"Validación: {len(X_val)} registros")
print(f"Test: {len(X_test)} registros")

# 5. VERIFICACIÓN DE LA DISTRIBUCIÓN DEL TARGET

print("\nDISTRIBUCIÓN DE ABANDONO POR CONJUNTO")
print("=" * 50)

for nombre, conjunto in [
    ("Entrenamiento", y_train),
    ("Validación", y_val),
    ("Test", y_test)
]:
    print(f"\n{nombre}:")
    print(conjunto.value_counts().sort_index())
    print((conjunto.value_counts(normalize=True).sort_index() * 100).round(2))

    # 6. VERIFICACIÓN DE ALUMNOS ENTRE CONJUNTOS

ids_train = set(df.loc[X_train.index, "id_alumno"])
ids_val = set(df.loc[X_val.index, "id_alumno"])
ids_test = set(df.loc[X_test.index, "id_alumno"])

print("\nVERIFICACIÓN DE ALUMNOS")
print("=" * 50)

print("Repetidos entre entrenamiento y validación:", len(ids_train & ids_val))
print("Repetidos entre entrenamiento y test:", len(ids_train & ids_test))
print("Repetidos entre validación y test:", len(ids_val & ids_test))

print("Total de alumnos únicos:", len(ids_train | ids_val | ids_test))

# 7. VERIFICACIÓN DE VALORES FALTANTES

print("\nVALORES FALTANTES POR CONJUNTO")
print("=" * 50)

for nombre, conjunto in [
    ("Entrenamiento", X_train),
    ("Validación", X_val),
    ("Test", X_test)
]:
    print(f"\n{nombre}:")
    print(conjunto[["variacion_asistencia", "inasistencias_60_dias"]].isna().sum())

# 8. CREACIÓN DE INDICADORES DE VALORES FALTANTES

for conjunto in [X_train, X_val, X_test]:
    conjunto["variacion_asistencia_faltante"] = (
        conjunto["variacion_asistencia"].isna().astype(int)
    )

    conjunto["inasistencias_60_dias_faltante"] = (
        conjunto["inasistencias_60_dias"].isna().astype(int)
    )

print("\nINDICADORES DE VALORES FALTANTES")
print("=" * 50)

for nombre, conjunto in [
    ("Entrenamiento", X_train),
    ("Validación", X_val),
    ("Test", X_test)
]:
    print(f"\n{nombre}:")
    print(conjunto[[
        "variacion_asistencia_faltante",
        "inasistencias_60_dias_faltante"
    ]].sum())

# 9. CÁLCULO DE MEDIANAS DEL ENTRENAMIENTO

medianas = X_train[
    ["variacion_asistencia", "inasistencias_60_dias"]
].median()

print("\nMEDIANAS DEL ENTRENAMIENTO")
print("=" * 50)

print(medianas)

# 10. IMPUTACIÓN DE VALORES FALTANTES

for conjunto in [X_train, X_val, X_test]:
    conjunto["variacion_asistencia"] = (
        conjunto["variacion_asistencia"].fillna(
            medianas["variacion_asistencia"]
        )
    )

    conjunto["inasistencias_60_dias"] = (
        conjunto["inasistencias_60_dias"].fillna(
            medianas["inasistencias_60_dias"]
        )
    )

print("\nVERIFICACIÓN DESPUÉS DE LA IMPUTACIÓN")
print("=" * 50)

for nombre, conjunto in [
    ("Entrenamiento", X_train),
    ("Validación", X_val),
    ("Test", X_test)
]:
    print(f"\n{nombre}:")
    print(conjunto[[
        "variacion_asistencia",
        "inasistencias_60_dias"
    ]].isna().sum())

# 11. VERIFICACIÓN FINAL DE INDICADORES

print("\nVERIFICACIÓN FINAL DE INDICADORES")
print("=" * 50)

for nombre, conjunto in [
    ("Entrenamiento", X_train),
    ("Validación", X_val),
    ("Test", X_test)
]:
    print(f"\n{nombre}:")
    print(conjunto[[
        "variacion_asistencia_faltante",
        "inasistencias_60_dias_faltante"
    ]].sum())

# 12. VERIFICACIÓN DE COLUMNAS

print("\nCOLUMNAS PARA EL MODELADO")
print("=" * 50)

print("Cantidad de variables predictoras:", X_train.shape[1])

print("\nColumnas:")
print(X_train.columns.tolist())

from sklearn.preprocessing import OneHotEncoder

# 13. CODIFICACIÓN DE LA VARIABLE CATEGÓRICA

# Crear el codificador
codificador = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

# Ajustar exclusivamente con entrenamiento
codificador.fit(X_train[["tipo_disciplina"]])

# Transformar los tres conjuntos
disciplinas_train = codificador.transform(
    X_train[["tipo_disciplina"]]
)

disciplinas_val = codificador.transform(
    X_val[["tipo_disciplina"]]
)

disciplinas_test = codificador.transform(
    X_test[["tipo_disciplina"]]
)

print("\nCATEGORÍAS DETECTADAS")
print("=" * 50)
print(codificador.categories_[0])

# 14. VERIFICACIÓN DE MATRICES CODIFICADAS

print("\nDIMENSIONES DE LAS MATRICES CODIFICADAS")
print("=" * 50)

print("Entrenamiento:", disciplinas_train.shape)
print("Validación:", disciplinas_val.shape)
print("Test:", disciplinas_test.shape)

# 15. INTEGRACIÓN DE DISCIPLINAS CODIFICADAS

nombres_disciplinas = codificador.get_feature_names_out(
    ["tipo_disciplina"]
)

for conjunto, disciplinas in [
    (X_train, disciplinas_train),
    (X_val, disciplinas_val),
    (X_test, disciplinas_test)
]:
    conjunto.drop(columns=["tipo_disciplina"], inplace=True)

    disciplinas_df = pd.DataFrame(
        disciplinas,
        columns=nombres_disciplinas,
        index=conjunto.index
    )

    conjunto[nombres_disciplinas] = disciplinas_df

print("\nDIMENSIONES DESPUÉS DE LA CODIFICACIÓN")
print("=" * 50)

print("Entrenamiento:", X_train.shape)
print("Validación:", X_val.shape)
print("Test:", X_test.shape)

# 16. VERIFICACIÓN DE TIPOS DE DATOS

print("\nTIPOS DE DATOS")
print("=" * 50)

print(X_train.dtypes)

print("\n¿Todas las columnas son numéricas?")
print(X_train.select_dtypes(exclude="number").columns.tolist())

# 17. VERIFICACIÓN FINAL DE LOS CONJUNTOS

for nombre, conjunto in [
    ("Entrenamiento", X_train),
    ("Validación", X_val),
    ("Test", X_test)
]:
    print(f"\n{nombre}")
    print("=" * 50)
    print("Dimensiones:", conjunto.shape)
    print("Valores faltantes:", conjunto.isna().sum().sum())
    print("Valores infinitos:", np.isinf(conjunto.select_dtypes(include="number")).sum().sum())

from sklearn.preprocessing import StandardScaler

# 18. IDENTIFICACIÓN DE VARIABLES PARA ESCALADO

columnas_escalado = [
    "dias_inactividad",
    "asistencias_60_dias",
    "variacion_asistencia",
    "inasistencias_60_dias",
    "demora_pago_dias",
    "antiguedad_meses"
]

print("\nVARIABLES SELECCIONADAS PARA ESCALADO")
print("=" * 50)

print(columnas_escalado)

# 19. ESCALADO DE VARIABLES PARA REGRESIÓN LOGÍSTICA

escalador = StandardScaler()

# Aprender parámetros y transformar entrenamiento
X_train_scaled = X_train.copy()
X_train_scaled[columnas_escalado] = escalador.fit_transform(
    X_train[columnas_escalado]
)

# Aplicar la misma transformación a validación y test
X_val_scaled = X_val.copy()
X_val_scaled[columnas_escalado] = escalador.transform(
    X_val[columnas_escalado]
)

X_test_scaled = X_test.copy()
X_test_scaled[columnas_escalado] = escalador.transform(
    X_test[columnas_escalado]
)

print("\nESCALADO COMPLETADO")
print("=" * 50)

print("Entrenamiento:", X_train_scaled.shape)
print("Validación:", X_val_scaled.shape)
print("Test:", X_test_scaled.shape)

# 20. VERIFICACIÓN DEL ESCALADO

print("\nVERIFICACIÓN DEL ESCALADO")
print("=" * 50)

print("\nMedias:")
print(X_train_scaled[columnas_escalado].mean().round(4))

print("\nDesvíos estándar:")
print(X_train_scaled[columnas_escalado].std().round(4))

from sklearn.dummy import DummyClassifier

# 21. MODELO BASELINE

modelo_baseline = DummyClassifier(strategy="most_frequent")

print("\nMODELO BASELINE")
print("=" * 50)
print("Estrategia:", modelo_baseline.strategy)
print("Clase mayoritaria:", y_train.mode()[0])

from sklearn.linear_model import LogisticRegression

# 22. REGRESIÓN LOGÍSTICA

modelo_logistico = LogisticRegression(
    max_iter=5000,
    random_state=42
)

print("\nREGRESIÓN LOGÍSTICA")
print("=" * 50)
print("Máximo de iteraciones:", modelo_logistico.max_iter)
print("Semilla:", modelo_logistico.random_state)

from sklearn.tree import DecisionTreeClassifier

# 23. ÁRBOL DE DECISIÓN

modelo_arbol = DecisionTreeClassifier(
    random_state=42
)

print("\nÁRBOL DE DECISIÓN")
print("=" * 50)
print("Semilla:", modelo_arbol.random_state)

from sklearn.ensemble import RandomForestClassifier

# 24. RANDOM FOREST

modelo_random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("\nRANDOM FOREST")
print("=" * 50)
print("Cantidad de árboles:", modelo_random_forest.n_estimators)
print("Semilla:", modelo_random_forest.random_state)
print("Procesamiento paralelo:", modelo_random_forest.n_jobs)

from sklearn.ensemble import GradientBoostingClassifier

# 25. GRADIENT BOOSTING

modelo_gradient_boosting = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

print("\nGRADIENT BOOSTING")
print("=" * 50)
print("Cantidad de árboles:", modelo_gradient_boosting.n_estimators)
print("Tasa de aprendizaje:", modelo_gradient_boosting.learning_rate)
print("Profundidad máxima:", modelo_gradient_boosting.max_depth)
print("Semilla:", modelo_gradient_boosting.random_state)

# 26. PREPARACIÓN DE DATOS PARA LOS MODELOS

# Regresión Logística: datos escalados
datos_logistico_train = X_train_scaled
datos_logistico_val = X_val_scaled
datos_logistico_test = X_test_scaled

# Modelos basados en árboles: datos sin escalar
datos_arboles_train = X_train
datos_arboles_val = X_val
datos_arboles_test = X_test

print("\nDATOS PREPARADOS PARA LOS MODELOS")
print("=" * 50)

print("Regresión Logística:", datos_logistico_train.shape)
print("Modelos basados en árboles:", datos_arboles_train.shape)

# 27. ENTRENAMIENTO DEL BASELINE

modelo_baseline.fit(
    datos_arboles_train,
    y_train
)

print("\nBASELINE ENTRENADO")
print("=" * 50)
print("Entrenamiento completado correctamente.")

# 28. PREDICCIONES DEL BASELINE

predicciones_baseline = modelo_baseline.predict(datos_arboles_val)

print("\nPREDICCIONES DEL BASELINE")
print("=" * 50)
print("Cantidad de predicciones:", len(predicciones_baseline))
print("Predicciones de abandono (1):", (predicciones_baseline == 1).sum())
print("Predicciones de permanencia (0):", (predicciones_baseline == 0).sum())

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 29. EVALUACIÓN DEL BASELINE

accuracy_baseline = accuracy_score(y_val, predicciones_baseline)

precision_baseline = precision_score(
    y_val, predicciones_baseline, zero_division=0
)

recall_baseline = recall_score(
    y_val, predicciones_baseline, zero_division=0
)

f1_baseline = f1_score(
    y_val, predicciones_baseline, zero_division=0
)

matriz_baseline = confusion_matrix(
    y_val, predicciones_baseline
)

print("\nEVALUACIÓN DEL BASELINE")
print("=" * 50)
print(f"Accuracy: {accuracy_baseline:.4f}")
print(f"Precision: {precision_baseline:.4f}")
print(f"Recall: {recall_baseline:.4f}")
print(f"F1-score: {f1_baseline:.4f}")

print("\nMatriz de confusión:")
print(matriz_baseline)

# GUARDAR MÉTRICAS - BASELINE

resultados_baseline = {
    "modelo": "Baseline",
    "accuracy": accuracy_baseline,
    "precision": precision_baseline,
    "recall": recall_baseline,
    "f1_score": f1_baseline
}

print("\nRESULTADOS GUARDADOS - BASELINE")
print("=" * 50)

print(resultados_baseline)

# 30. ENTRENAMIENTO DE REGRESIÓN LOGÍSTICA

modelo_logistico.fit(
    datos_logistico_train,
    y_train
)

print("\nREGRESIÓN LOGÍSTICA ENTRENADA")
print("=" * 50)
print("Entrenamiento completado correctamente.")

# 31. PROBABILIDADES DE ABANDONO - REGRESIÓN LOGÍSTICA

probabilidades_logistico = modelo_logistico.predict_proba(
    datos_logistico_val
)[:, 1]

print("\nPROBABILIDADES GENERADAS")
print("=" * 50)
print("Cantidad de probabilidades:", len(probabilidades_logistico))
print("\nPrimeras 10 probabilidades:")
print(probabilidades_logistico[:10])

# 32. RESUMEN DE PROBABILIDADES - REGRESIÓN LOGÍSTICA

print("\nRESUMEN DE PROBABILIDADES")
print("=" * 50)

print(pd.Series(probabilidades_logistico).describe())

# 33. PREDICCIONES INICIALES - REGRESIÓN LOGÍSTICA

predicciones_logistico = modelo_logistico.predict(
    datos_logistico_val
)

print("\nPREDICCIONES INICIALES - REGRESIÓN LOGÍSTICA")
print("=" * 50)

print("Cantidad de predicciones:", len(predicciones_logistico))
print("Predicciones de abandono (1):", (predicciones_logistico == 1).sum())
print("Predicciones de permanencia (0):", (predicciones_logistico == 0).sum())

# 34. MATRIZ DE CONFUSIÓN - REGRESIÓN LOGÍSTICA

matriz_logistico = confusion_matrix(
    y_val,
    predicciones_logistico
)

print("\nMATRIZ DE CONFUSIÓN - REGRESIÓN LOGÍSTICA")
print("=" * 50)
print(matriz_logistico)

# 35. MÉTRICAS - REGRESIÓN LOGÍSTICA

accuracy_logistico = accuracy_score(y_val, predicciones_logistico)

precision_logistico = precision_score(
    y_val, predicciones_logistico, zero_division=0
)

recall_logistico = recall_score(
    y_val, predicciones_logistico, zero_division=0
)

f1_logistico = f1_score(
    y_val, predicciones_logistico, zero_division=0
)

print("\nMÉTRICAS - REGRESIÓN LOGÍSTICA")
print("=" * 50)

print(f"Accuracy:  {accuracy_logistico:.4f}")
print(f"Precision: {precision_logistico:.4f}")
print(f"Recall:    {recall_logistico:.4f}")
print(f"F1-score:  {f1_logistico:.4f}")

# 36. GUARDAR MÉTRICAS - REGRESIÓN LOGÍSTICA

resultados_logistico = {
    "modelo": "Regresión Logística",
    "accuracy": accuracy_logistico,
    "precision": precision_logistico,
    "recall": recall_logistico,
    "f1_score": f1_logistico
}

print("\nRESULTADOS GUARDADOS - REGRESIÓN LOGÍSTICA")
print("=" * 50)

for metrica, valor in resultados_logistico.items():
    print(f"{metrica}: {valor}")


# 37. ENTRENAMIENTO DEL ÁRBOL DE DECISIÓN

modelo_arbol.fit(
    datos_arboles_train,
    y_train
)

print("\nÁRBOL DE DECISIÓN ENTRENADO")
print("=" * 50)
print("Entrenamiento completado correctamente.")

# 38. PROBABILIDADES DE ABANDONO - ÁRBOL DE DECISIÓN

probabilidades_arbol = modelo_arbol.predict_proba(
    datos_arboles_val
)[:, 1]

print("\nPROBABILIDADES GENERADAS - ÁRBOL DE DECISIÓN")
print("=" * 50)

print("Cantidad de probabilidades:", len(probabilidades_arbol))
print("\nPrimeras 10 probabilidades:")
print(probabilidades_arbol[:10])

# 39. RESUMEN DE PROBABILIDADES - ÁRBOL DE DECISIÓN

print("\nRESUMEN DE PROBABILIDADES - ÁRBOL DE DECISIÓN")
print("=" * 50)

print(pd.Series(probabilidades_arbol).describe())

# 40. PREDICCIONES INICIALES - ÁRBOL DE DECISIÓN

predicciones_arbol = modelo_arbol.predict(
    datos_arboles_val
)

print("\nPREDICCIONES INICIALES - ÁRBOL DE DECISIÓN")
print("=" * 50)

print("Cantidad de predicciones:", len(predicciones_arbol))
print("Predicciones de abandono (1):", (predicciones_arbol == 1).sum())
print("Predicciones de permanencia (0):", (predicciones_arbol == 0).sum())

# 41. MATRIZ DE CONFUSIÓN - ÁRBOL DE DECISIÓN

matriz_arbol = confusion_matrix(
    y_val,
    predicciones_arbol
)

print("\nMATRIZ DE CONFUSIÓN - ÁRBOL DE DECISIÓN")
print("=" * 50)
print(matriz_arbol)

# 42. MÉTRICAS - ÁRBOL DE DECISIÓN

accuracy_arbol = accuracy_score(y_val, predicciones_arbol)

precision_arbol = precision_score(
    y_val, predicciones_arbol, zero_division=0
)

recall_arbol = recall_score(
    y_val, predicciones_arbol, zero_division=0
)

f1_arbol = f1_score(
    y_val, predicciones_arbol, zero_division=0
)

print("\nMÉTRICAS - ÁRBOL DE DECISIÓN")
print("=" * 50)

print(f"Accuracy:  {accuracy_arbol:.4f}")
print(f"Precision: {precision_arbol:.4f}")
print(f"Recall:    {recall_arbol:.4f}")
print(f"F1-score:  {f1_arbol:.4f}")

# 43. GUARDAR MÉTRICAS - ÁRBOL DE DECISIÓN

resultados_arbol = {
    "modelo": "Árbol de Decisión",
    "accuracy": accuracy_arbol,
    "precision": precision_arbol,
    "recall": recall_arbol,
    "f1_score": f1_arbol
}

print("\nRESULTADOS GUARDADOS - ÁRBOL DE DECISIÓN")
print("=" * 50)

for metrica, valor in resultados_arbol.items():
    print(f"{metrica}: {valor}")

# 44. ENTRENAMIENTO DE RANDOM FOREST

modelo_random_forest.fit(
    datos_arboles_train,
    y_train
)

print("\nRANDOM FOREST ENTRENADO")
print("=" * 50)
print("Entrenamiento completado correctamente.")

# 45. PROBABILIDADES DE ABANDONO - RANDOM FOREST

probabilidades_random_forest = modelo_random_forest.predict_proba(
    datos_arboles_val
)[:, 1]

print("\nPROBABILIDADES GENERADAS - RANDOM FOREST")
print("=" * 50)

print("Cantidad de probabilidades:", len(probabilidades_random_forest))
print("\nPrimeras 10 probabilidades:")
print(probabilidades_random_forest[:10])

# 46. RESUMEN DE PROBABILIDADES - RANDOM FOREST

print("\nRESUMEN DE PROBABILIDADES - RANDOM FOREST")
print("=" * 50)

print(pd.Series(probabilidades_random_forest).describe())

# 47. PREDICCIONES INICIALES - RANDOM FOREST

predicciones_random_forest = modelo_random_forest.predict(
    datos_arboles_val
)

print("\nPREDICCIONES INICIALES - RANDOM FOREST")
print("=" * 50)

print("Cantidad de predicciones:", len(predicciones_random_forest))
print("Predicciones de abandono (1):", (predicciones_random_forest == 1).sum())
print("Predicciones de permanencia (0):", (predicciones_random_forest == 0).sum())

# 48. MATRIZ DE CONFUSIÓN - RANDOM FOREST

matriz_random_forest = confusion_matrix(
    y_val,
    predicciones_random_forest
)

print("\nMATRIZ DE CONFUSIÓN - RANDOM FOREST")
print("=" * 50)

print(matriz_random_forest)

# 49. MÉTRICAS - RANDOM FOREST

accuracy_random_forest = accuracy_score(
    y_val, predicciones_random_forest
)

precision_random_forest = precision_score(
    y_val, predicciones_random_forest, zero_division=0
)

recall_random_forest = recall_score(
    y_val, predicciones_random_forest, zero_division=0
)

f1_random_forest = f1_score(
    y_val, predicciones_random_forest, zero_division=0
)

print("\nMÉTRICAS - RANDOM FOREST")
print("=" * 50)

print(f"Accuracy:  {accuracy_random_forest:.4f}")
print(f"Precision: {precision_random_forest:.4f}")
print(f"Recall:    {recall_random_forest:.4f}")
print(f"F1-score:  {f1_random_forest:.4f}")

# 50. GUARDAR MÉTRICAS - RANDOM FOREST

resultados_random_forest = {
    "modelo": "Random Forest",
    "accuracy": accuracy_random_forest,
    "precision": precision_random_forest,
    "recall": recall_random_forest,
    "f1_score": f1_random_forest
}

print("\nRESULTADOS GUARDADOS - RANDOM FOREST")
print("=" * 50)
print(resultados_random_forest)

# 51. ENTRENAMIENTO DE GRADIENT BOOSTING

modelo_gradient_boosting.fit(
    datos_arboles_train,
    y_train
)

print("\nGRADIENT BOOSTING ENTRENADO")
print("=" * 50)

print("Entrenamiento completado correctamente.")

# 52. PROBABILIDADES DE ABANDONO - GRADIENT BOOSTING

probabilidades_gradient_boosting = modelo_gradient_boosting.predict_proba(
    datos_arboles_val
)[:, 1]

print("\nPROBABILIDADES GENERADAS - GRADIENT BOOSTING")
print("=" * 50)

print("Cantidad de probabilidades:", len(probabilidades_gradient_boosting))
print("\nPrimeras 10 probabilidades:")
print(probabilidades_gradient_boosting[:10])

# 53. RESUMEN DE PROBABILIDADES - GRADIENT BOOSTING

print("\nRESUMEN DE PROBABILIDADES - GRADIENT BOOSTING")
print("=" * 50)

print(pd.Series(probabilidades_gradient_boosting).describe())

# 54. PREDICCIONES INICIALES - GRADIENT BOOSTING

predicciones_gradient_boosting = modelo_gradient_boosting.predict(
    datos_arboles_val
)

print("\nPREDICCIONES INICIALES - GRADIENT BOOSTING")
print("=" * 50)

print("Cantidad de predicciones:", len(predicciones_gradient_boosting))
print("Predicciones de abandono (1):", (predicciones_gradient_boosting == 1).sum())
print("Predicciones de permanencia (0):", (predicciones_gradient_boosting == 0).sum())

# 55. MATRIZ DE CONFUSIÓN - GRADIENT BOOSTING

matriz_gradient_boosting = confusion_matrix(
    y_val,
    predicciones_gradient_boosting
)

print("\nMATRIZ DE CONFUSIÓN - GRADIENT BOOSTING")
print("=" * 50)

print(matriz_gradient_boosting)

# 56. MÉTRICAS - GRADIENT BOOSTING

accuracy_gradient_boosting = accuracy_score(
    y_val, predicciones_gradient_boosting
)

precision_gradient_boosting = precision_score(
    y_val, predicciones_gradient_boosting, zero_division=0
)

recall_gradient_boosting = recall_score(
    y_val, predicciones_gradient_boosting, zero_division=0
)

f1_gradient_boosting = f1_score(
    y_val, predicciones_gradient_boosting, zero_division=0
)

print("\nMÉTRICAS - GRADIENT BOOSTING")
print("=" * 50)

print(f"Accuracy:  {accuracy_gradient_boosting:.4f}")
print(f"Precision: {precision_gradient_boosting:.4f}")
print(f"Recall:    {recall_gradient_boosting:.4f}")
print(f"F1-score:  {f1_gradient_boosting:.4f}")

# 57. GUARDAR MÉTRICAS - GRADIENT BOOSTING

resultados_gradient_boosting = {
    "modelo": "Gradient Boosting",
    "accuracy": accuracy_gradient_boosting,
    "precision": precision_gradient_boosting,
    "recall": recall_gradient_boosting,
    "f1_score": f1_gradient_boosting
}

print("\nRESULTADOS GUARDADOS - GRADIENT BOOSTING")
print("=" * 50)

print(resultados_gradient_boosting)

# 58. TABLA COMPARATIVA DE LOS CINCO MODELOS

resultados_modelos = [
    resultados_baseline,
    resultados_logistico,
    resultados_arbol,
    resultados_random_forest,
    resultados_gradient_boosting
]

tabla_comparativa = pd.DataFrame(resultados_modelos)

print("\nCOMPARACIÓN DE LOS CINCO MODELOS")
print("=" * 70)

print(tabla_comparativa.to_string(index=False))


# 59. ANÁLISIS DE UMBRALES DE CLASIFICACIÓN

umbrales = np.arange(0.10, 0.51, 0.05)

modelos_probabilidades = {
    "Regresión Logística": probabilidades_logistico,
    "Árbol de Decisión": probabilidades_arbol,
    "Random Forest": probabilidades_random_forest,
    "Gradient Boosting": probabilidades_gradient_boosting
}

print("\nANÁLISIS DE UMBRALES")
print("=" * 70)

for nombre_modelo, probabilidades in modelos_probabilidades.items():

    print(f"\nMODELO: {nombre_modelo}")
    print("-" * 70)

    for umbral in umbrales:

        predicciones = (probabilidades >= umbral).astype(int)

        recall = recall_score(y_val, predicciones, zero_division=0)
        precision = precision_score(y_val, predicciones, zero_division=0)
        f1 = f1_score(y_val, predicciones, zero_division=0)

        print(
            f"Umbral: {umbral:.2f} | "
            f"Recall: {recall:.4f} | "
            f"Precision: {precision:.4f} | "
            f"F1: {f1:.4f}"
        )


# 60. MATRICES DE CONFUSIÓN CON UMBRAL 0.20

umbral_seleccionado = 0.20

# Regresión Logística
predicciones_logistico_020 = (
    probabilidades_logistico >= umbral_seleccionado
).astype(int)

matriz_logistico_020 = confusion_matrix(
    y_val, predicciones_logistico_020
)

# Gradient Boosting
predicciones_gradient_020 = (
    probabilidades_gradient_boosting >= umbral_seleccionado
).astype(int)

matriz_gradient_020 = confusion_matrix(
    y_val, predicciones_gradient_020
)

print("\nMATRIZ DE CONFUSIÓN - REGRESIÓN LOGÍSTICA")
print("=" * 60)
print(matriz_logistico_020)

tn, fp, fn, tp = matriz_logistico_020.ravel()

print(f"Verdaderos negativos (TN): {tn}")
print(f"Falsos positivos (FP): {fp}")
print(f"Falsos negativos (FN): {fn}")
print(f"Verdaderos positivos (TP): {tp}")

print("\nMATRIZ DE CONFUSIÓN - GRADIENT BOOSTING")
print("=" * 60)
print(matriz_gradient_020)

tn, fp, fn, tp = matriz_gradient_020.ravel()

print(f"Verdaderos negativos (TN): {tn}")
print(f"Falsos positivos (FP): {fp}")
print(f"Falsos negativos (FN): {fn}")
print(f"Verdaderos positivos (TP): {tp}")



# 61. EVALUACIÓN DEL RECALL POR DISCIPLINA

resultados_disciplina = []

# Recuperar las disciplinas originales de los alumnos de validación
disciplinas_val = df.loc[X_val.index, "tipo_disciplina"]

for nombre_modelo, predicciones in [
    ("Regresión Logística", predicciones_logistico_020),
    ("Gradient Boosting", predicciones_gradient_020)
]:

    for disciplina in sorted(disciplinas_val.unique()):

        mascara = disciplinas_val == disciplina

        y_real_disciplina = y_val[mascara]
        y_pred_disciplina = predicciones[mascara]

        abandonos_reales = int(y_real_disciplina.sum())

        abandonos_detectados = int(
            ((y_real_disciplina == 1) & (y_pred_disciplina == 1)).sum()
        )

        recall_disciplina = recall_score(
            y_real_disciplina,
            y_pred_disciplina,
            zero_division=0
        )

        resultados_disciplina.append({
            "modelo": nombre_modelo,
            "disciplina": disciplina,
            "alumnos": len(y_real_disciplina),
            "abandonos_reales": abandonos_reales,
            "abandonos_detectados": abandonos_detectados,
            "recall": recall_disciplina
        })

tabla_recall_disciplina = pd.DataFrame(resultados_disciplina)

print("\nRECALL POR DISCIPLINA")
print("=" * 90)

print(
    tabla_recall_disciplina.to_string(
        index=False,
        formatters={"recall": lambda x: f"{x:.2%}"}
    )
)

from sklearn.metrics import brier_score_loss

# 62. EVALUACIÓN DE CALIBRACIÓN

print("\nEVALUACIÓN DE CALIBRACIÓN")
print("=" * 70)

for nombre_modelo, probabilidades in [
    ("Regresión Logística", probabilidades_logistico),
    ("Gradient Boosting", probabilidades_gradient_boosting)
]:

    datos_calibracion = pd.DataFrame({
        "probabilidad": probabilidades,
        "abandono_real": y_val.to_numpy()
    })

    # Dividir las probabilidades en cinco grupos
    datos_calibracion["grupo"] = pd.qcut(
        datos_calibracion["probabilidad"],
        q=5,
        duplicates="drop"
    )

    # Comparar riesgo estimado con abandono observado
    tabla_calibracion = (
        datos_calibracion
        .groupby("grupo", observed=True)
        .agg(
            cantidad_alumnos=("abandono_real", "count"),
            probabilidad_media=("probabilidad", "mean"),
            abandono_observado=("abandono_real", "mean")
        )
        .reset_index()
    )

    # Calcular el Brier Score
    brier = brier_score_loss(
        y_val,
        probabilidades
    )

    print(f"\nMODELO: {nombre_modelo}")
    print("-" * 70)

    print(tabla_calibracion.to_string(
        index=False,
        formatters={
            "probabilidad_media": lambda x: f"{x:.2%}",
            "abandono_observado": lambda x: f"{x:.2%}"
        }
    ))

    print(f"\nBrier Score: {brier:.4f}")

from sklearn.inspection import permutation_importance


# 63. INTERPRETABILIDAD - PERMUTATION IMPORTANCE

print("\nINTERPRETABILIDAD - PERMUTATION IMPORTANCE")
print("=" * 80)

# Recuperar las variables originales del conjunto de validación
X_val_original = df.loc[X_val.index].drop(
    columns=["id_alumno", "nombre_alumno", "abandona"]
)

# Evaluar los dos modelos seleccionados para el análisis
for nombre_modelo, modelo in [
    ("Regresión Logística", modelo_logistico),
    ("Gradient Boosting", modelo_gradient_boosting)
]:

    # Preparar los datos según el modelo
    if nombre_modelo == "Regresión Logística":
        datos_validacion = X_val_scaled
    else:
        datos_validacion = X_val

    # Calcular importancia por permutación
    importancia = permutation_importance(
        modelo,
        datos_validacion,
        y_val,
        scoring="recall",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    # Crear tabla de resultados
    tabla_importancia = pd.DataFrame({
        "variable": X_val.columns,
        "importancia_media": importancia.importances_mean,
        "desvio_estandar": importancia.importances_std
    })

    # Ordenar de mayor a menor importancia
    tabla_importancia = tabla_importancia.sort_values(
        by="importancia_media",
        ascending=False
    )

    print(f"\nMODELO: {nombre_modelo}")
    print("-" * 80)

    print(tabla_importancia.to_string(
        index=False,
        formatters={
            "importancia_media": lambda x: f"{x:.4f}",
            "desvio_estandar": lambda x: f"{x:.4f}"
        }
    ))

# 64. EVALUACIÓN FINAL DEL MODELO EN TEST

print("\nEVALUACIÓN FINAL DEL MODELO EN TEST")
print("=" * 80)

# Generar probabilidades de abandono
probabilidades_test = modelo_logistico.predict_proba(
    X_test_scaled
)[:, 1]

# Aplicar el umbral seleccionado en validación
umbral_final = 0.20

predicciones_test = (
    probabilidades_test >= umbral_final
).astype(int)

# Calcular métricas
accuracy_test = accuracy_score(y_test, predicciones_test)
precision_test = precision_score(
    y_test, predicciones_test, zero_division=0
)
recall_test = recall_score(
    y_test, predicciones_test, zero_division=0
)
f1_test = f1_score(
    y_test, predicciones_test, zero_division=0
)

# Matriz de confusión
matriz_test = confusion_matrix(
    y_test, predicciones_test
)

print("\nMODELO: Regresión Logística")
print(f"Umbral seleccionado: {umbral_final}")
print(f"Cantidad de alumnos: {len(y_test)}")

print("\nMÉTRICAS FINALES")
print("-" * 80)
print(f"Accuracy:  {accuracy_test:.4f} ({accuracy_test:.2%})")
print(f"Precision: {precision_test:.4f} ({precision_test:.2%})")
print(f"Recall:    {recall_test:.4f} ({recall_test:.2%})")
print(f"F1-score:  {f1_test:.4f} ({f1_test:.2%})")

print("\nMATRIZ DE CONFUSIÓN")
print("-" * 80)
print(matriz_test)

tn, fp, fn, tp = matriz_test.ravel()

print("\nDETALLE DE LA MATRIZ")
print(f"Verdaderos negativos (TN): {tn}")
print(f"Falsos positivos (FP):     {fp}")
print(f"Falsos negativos (FN):     {fn}")
print(f"Verdaderos positivos (TP): {tp}")


# 65. RECALL FINAL POR DISCIPLINA EN TEST

print("\nRECALL FINAL POR DISCIPLINA EN TEST")
print("=" * 90)

# Recuperar las disciplinas originales del conjunto Test
disciplinas_test = df.loc[X_test.index, "tipo_disciplina"]

resultados_recall_test = []

for disciplina in sorted(disciplinas_test.unique()):

    mascara = disciplinas_test == disciplina

    y_real_disciplina = y_test[mascara]
    y_pred_disciplina = predicciones_test[mascara]

    abandonos_reales = int(y_real_disciplina.sum())

    abandonos_detectados = int(
        ((y_real_disciplina == 1) & (y_pred_disciplina == 1)).sum()
    )

    recall_disciplina = recall_score(
        y_real_disciplina,
        y_pred_disciplina,
        zero_division=0
    )

    resultados_recall_test.append({
        "disciplina": disciplina,
        "alumnos": len(y_real_disciplina),
        "abandonos_reales": abandonos_reales,
        "abandonos_detectados": abandonos_detectados,
        "recall": recall_disciplina
    })

tabla_recall_test = pd.DataFrame(resultados_recall_test)

print(tabla_recall_test.to_string(
    index=False,
    formatters={
        "recall": lambda x: f"{x:.2%}"
    }
))

# 66. REGISTRO DE REPRODUCIBILIDAD

import sklearn
import sys

print("\nREGISTRO DE REPRODUCIBILIDAD")
print("=" * 70)

# Versiones del entorno
print("\nVERSIONES DE SOFTWARE")
print("-" * 70)
print("Python:", sys.version.split()[0])
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__)

# Configuración de la división de datos
print("\nDIVISIÓN DE LOS DATOS")
print("-" * 70)
print("Semilla aleatoria:", 42)
print("Entrenamiento:", len(X_train), "alumnos (70%)")
print("Validación:", len(X_val), "alumnos (15%)")
print("Test:", len(X_test), "alumnos (15%)")

# Modelo seleccionado
print("\nMODELO SELECCIONADO")
print("-" * 70)
print("Modelo: Regresión Logística")
print("Umbral final:", umbral_final)

print("\nPARÁMETROS DEL MODELO")
print("-" * 70)

parametros_modelo = modelo_logistico.get_params()

for parametro in ["max_iter", "random_state", "solver", "C"]:
    print(f"{parametro}: {parametros_modelo[parametro]}")

# Métricas de la evaluación final
print("\nMÉTRICAS FINALES EN TEST")
print("-" * 70)
print(f"Accuracy:  {accuracy_test:.4f}")
print(f"Precision: {precision_test:.4f}")
print(f"Recall:    {recall_test:.4f}")
print(f"F1-score:  {f1_test:.4f}")

print("\nRegistro de reproducibilidad generado correctamente.")

import joblib

# 67. GUARDADO DEL MODELO Y OBJETOS DE PROCESAMIENTO

# Crear carpeta para guardar el modelo
CARPETA_MODELOS = BASE_DIR / "models"
CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)

# Registrar el orden exacto de las columnas utilizadas
columnas_modelado = X_train_scaled.columns.tolist()

# Reunir todos los objetos necesarios
artefactos_modelo = {
    "modelo": modelo_logistico,
    "escalador": escalador,
    "codificador": codificador,
    "medianas": medianas,
    "columnas_escalado": columnas_escalado,
    "columnas_modelado": columnas_modelado,
    "umbral": umbral_final
}

# Ruta del archivo
RUTA_MODELO = CARPETA_MODELOS / "modelo_fidelizacion.joblib"

# Guardar los objetos
joblib.dump(artefactos_modelo, RUTA_MODELO)

print("\nGUARDADO DEL MODELO")
print("=" * 70)
print("Archivo guardado correctamente:")
print(RUTA_MODELO)
print("\nObjetos guardados:")

for nombre in artefactos_modelo:
    print("-", nombre)

# 68. VERIFICACIÓN DE LOS ARTEFACTOS GUARDADOS

# Cargar el archivo guardado
artefactos_cargados = joblib.load(RUTA_MODELO)

print("\nVERIFICACIÓN DEL MODELO GUARDADO")
print("=" * 70)

# Comprobar que estén todos los objetos
print("Objetos recuperados:")
for nombre in artefactos_cargados:
    print("-", nombre)

# Verificar información principal
print("\nModelo:", type(artefactos_cargados["modelo"]).__name__)
print("Escalador:", type(artefactos_cargados["escalador"]).__name__)
print("Codificador:", type(artefactos_cargados["codificador"]).__name__)
print("Umbral:", artefactos_cargados["umbral"])

# Verificar cantidad de variables
print("\nVariables esperadas por el modelo:",
      artefactos_cargados["modelo"].n_features_in_)

print("Columnas guardadas:",
      len(artefactos_cargados["columnas_modelado"]))

print("\nVerificación finalizada.")

import json

# 69. GUARDADO DE MÉTRICAS DEL MODELO

metricas = {
    "modelo": "Regresión Logística",
    "umbral": float(umbral_final),
    "conjunto_evaluacion": "Test",
    "cantidad_alumnos": 750,
    "accuracy": float(accuracy_test),
    "precision": float(precision_test),
    "recall": float(recall_test),
    "f1_score": float(f1_test)
}

# Ruta del archivo JSON
RUTA_METRICAS = CARPETA_MODELOS / "metricas.json"

# Guardar las métricas
with open(RUTA_METRICAS, "w", encoding="utf-8") as archivo:
    json.dump(metricas, archivo, indent=4, ensure_ascii=False)

print("\nGUARDADO DE MÉTRICAS")
print("=" * 70)
print("Archivo guardado correctamente:")
print(RUTA_METRICAS)

print("\nMétricas almacenadas:")
for nombre, valor in metricas.items():
    print(f"{nombre}: {valor}")