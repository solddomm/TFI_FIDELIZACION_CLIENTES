from pathlib import Path
from itertools import combinations
import random

import numpy as np
import pandas as pd


# 1. CONFIGURACIÓN GENERAL

CANTIDAD_ALUMNOS = 5000
SEMILLA = 42

# Ruta principal del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_DISCIPLINAS = BASE_DIR / "data" / "raw" / "disciplinas.csv"
RUTA_ALUMNOS = BASE_DIR / "data" / "raw" / "alumnos.csv"
RUTA_ASISTENCIAS = BASE_DIR / "data" / "raw" / "asistencias.csv"
RUTA_PAGOS = BASE_DIR / "data" / "raw" / "pagos.csv"

# Generadores aleatorios reproducibles
rng = np.random.default_rng(SEMILLA)
generador_nombres = random.Random(SEMILLA)

# 2. LISTAS PARA GENERAR NOMBRES COMPLETOS

nombres = [
    "Sofia", "Valentina", "Martina", "Camila", "Lucia",
    "Maria", "Julieta", "Agustina", "Victoria", "Catalina",
    "Florencia", "Milagros", "Antonella", "Emilia", "Paula",
    "Carolina", "Daniela", "Micaela", "Candela", "Rocio",
    "Mateo", "Benjamin", "Santiago", "Tomas", "Joaquin",
    "Lautaro", "Thiago", "Nicolas", "Franco", "Lucas",
    "Facundo", "Agustin", "Juan", "Gabriel", "Martin",
    "Federico", "Maximiliano", "Ignacio", "Bruno", "Ezequiel",
    "Abril", "Aitana", "Alma", "Amparo", "Ana",
    "Bianca", "Brenda", "Clara", "Delfina", "Elena",
    "Elisa", "Guadalupe", "Josefina", "Lara", "Lola",
    "Malena", "Mora", "Olivia", "Renata", "Uma",
    "Valentino", "Alejandro", "Andres", "Bautista", "Benicio",
    "Dante", "Damian", "Esteban", "Felipe", "Francisco",
    "Jeremias", "Leonardo", "Lisandro", "Manuel", "Mariano",
    "Nahuel", "Pedro", "Ramiro", "Salvador", "Valentin",
    "Aaron", "Alan", "Alexis", "Ariel", "Cristian",
    "David", "Enzo", "Gonzalo", "Hernan", "Ivan",
    "Kevin", "Leandro", "Matias", "Pablo", "Rafael",
    "Rodrigo", "Simon", "Ulises", "Vicente", "Walter"
]

apellidos = [
    "Gonzalez", "Rodriguez", "Gomez", "Fernandez", "Lopez",
    "Martinez", "Diaz", "Perez", "Sanchez", "Romero",
    "Sosa", "Torres", "Alvarez", "Ruiz", "Ramirez",
    "Flores", "Acosta", "Benitez", "Medina", "Herrera",
    "Suarez", "Aguirre", "Gimenez", "Gutierrez", "Molina",
    "Silva", "Castro", "Rojas", "Ortiz", "Nunez",
    "Luna", "Cabrera", "Rios", "Vega", "Mendez",
    "Pereyra", "Quiroga", "Coronel", "Navarro", "Campos",
    "Alonso", "Andrada", "Arias", "Avila", "Barrios",
    "Bravo", "Bustos", "Calderon", "Cano", "Cardozo",
    "Carrizo", "Ceballos", "Cisneros", "Contreras", "Correa",
    "Cortes", "Cruz", "Delgado", "Dominguez", "Duarte",
    "Escobar", "Espinosa", "Farias", "Figueroa", "Franco",
    "Gallardo", "Garcia", "Gil", "Godoy", "Guerra",
    "Ibarra", "Juarez", "Ledesma", "Leiva", "Lorenzo",
    "Lucero", "Maldonado", "Marquez", "Miranda", "Montes",
    "Morales", "Moreno", "Moyano", "Ojeda", "Oliva",
    "Orellana", "Pacheco", "Palacios", "Paz", "Peralta",
    "Ponce", "Prieto", "Ramos", "Roldan", "Salas",
    "Salazar", "Soria", "Soto", "Toledo", "Valdez"
]

# Verificar cantidad y unicidad de nombres y apellidos

assert len(nombres) == 100
assert len(apellidos) == 100

assert len(set(nombres)) == len(nombres)
assert len(set(apellidos)) == len(apellidos)

print("Nombres disponibles:", len(nombres))
print("Apellidos disponibles:", len(apellidos))
print("Combinaciones posibles:", len(nombres) * len(apellidos))

# 3. GENERAR COMBINACIONES DE NOMBRES ÚNICOS

combinaciones = [
    f"{nombre} {apellido}"
    for nombre in nombres
    for apellido in apellidos
]

if len(combinaciones) < CANTIDAD_ALUMNOS:
    raise ValueError("No hay suficientes combinaciones de nombres.")

nombres_completos = generador_nombres.sample(
    combinaciones,
    CANTIDAD_ALUMNOS
)

# 4. LEER LAS DISCIPLINAS

if not RUTA_DISCIPLINAS.exists():
    raise FileNotFoundError(
        f"No se encontró el archivo: {RUTA_DISCIPLINAS}"
    )

disciplinas = pd.read_csv(RUTA_DISCIPLINAS)

if len(disciplinas) != 9:
    raise ValueError("El archivo disciplinas.csv debe tener 9 registros.")

if disciplinas["id_disciplina"].duplicated().any():
    raise ValueError("Hay identificadores de disciplina duplicados.")


# 5. DISTRIBUCIÓN PROBABILÍSTICA DE DISCIPLINAS

ids_disciplinas = [1, 2, 3, 4, 5, 6, 7, 8, 9]

probabilidades = [
    0.30,  # Gimnasio
    0.12,  # Pilates
    0.12,  # Fútbol
    0.08,  # Vóley
    0.08,  # Básquet
    0.07,  # Tenis
    0.07,  # Hockey
    0.08,  # Boxeo
    0.08   # Karate
]

disciplinas_asignadas = rng.choice(
    ids_disciplinas,
    size=CANTIDAD_ALUMNOS,
    p=probabilidades
)


# 6. GENERAR ANTIGÜEDAD

antiguedades = rng.integers(
    low=1,
    high=61,
    size=CANTIDAD_ALUMNOS
)


# 7. CONSTRUIR EL DATASET DE ALUMNOS

alumnos = pd.DataFrame({
    "id_alumno": range(1, CANTIDAD_ALUMNOS + 1),
    "nombre_alumno": nombres_completos,
    "id_disciplina": disciplinas_asignadas,
    "antiguedad_meses": antiguedades
})


# 8. ASIGNAR PERFILES INTERNOS A LOS ALUMNOS

perfiles = [
    "comprometido",
    "perdida_gradual",
    "dificultades_economicas_horarias",
    "riesgo_creciente"
]

probabilidades_perfiles = [0.25, 0.25, 0.25, 0.25]

perfiles_asignados = rng.choice(
    perfiles,
    size=CANTIDAD_ALUMNOS,
    p=probabilidades_perfiles
)

# Diccionario interno: ID del alumno -> perfil
# No se agrega al CSV ni se guarda en PostgreSQL.

perfil_por_alumno = dict(
    zip(alumnos["id_alumno"], perfiles_asignados)
)

# 9. PLANIFICAR LOS DÍAS FIJOS DE CLASE

# Representación de los días:
# 0 = lunes
# 1 = martes
# 2 = miércoles
# 3 = jueves
# 4 = viernes
# 5 = sábado

dias_semana = range(6)

combinaciones_dos_dias = list(
    combinations(dias_semana, 2)
)

combinaciones_tres_dias = list(
    combinations(dias_semana, 3)
)

# Diccionario interno: ID del alumno -> días fijos de clase
dias_clase_por_alumno = {}

for alumno in alumnos.itertuples(index=False):

    id_alumno = alumno.id_alumno
    id_disciplina = alumno.id_disciplina

    # Gimnasio y Boxeo no tienen clases programadas.
    if id_disciplina in [1, 8]:
        continue

    # Pilates: 50 % de probabilidad de tener 2 o 3 clases.
    if id_disciplina == 2:
        cantidad_clases = generador_nombres.choice([2, 3])

    # Las otras disciplinas programadas tienen 2 clases.
    else:
        cantidad_clases = 2

    if cantidad_clases == 2:
        dias_elegidos = generador_nombres.choice(
            combinaciones_dos_dias
        )
    else:
        dias_elegidos = generador_nombres.choice(
            combinaciones_tres_dias
        )

    dias_clase_por_alumno[id_alumno] = dias_elegidos

# 10. PROBABILIDADES DE ASISTENCIA A CLASES PROGRAMADAS

probabilidades_asistencia_clases = {
    "comprometido": {
        5: 0.95,
        6: 0.95,
        7: 0.30
    },
    "perdida_gradual": {
        5: 0.90,
        6: 0.75,
        7: 0.12
    },
    "dificultades_economicas_horarias": {
        5: 0.75,
        6: 0.55,
        7: 0.08
    },
    "riesgo_creciente": {
        5: 0.65,
        6: 0.40,
        7: 0.03
    }
}

# 11. PROBABILIDADES DE ACCESO A GIMNASIO Y BOXEO

probabilidades_acceso_flexible = {
    "comprometido": {
        5: 0.98,
        6: 0.98,
        7: 0.55
    },
    "perdida_gradual": {
        5: 0.90,
        6: 0.75,
        7: 0.25
    },
    "dificultades_economicas_horarias": {
        5: 0.75,
        6: 0.60,
        7: 0.15
    },
    "riesgo_creciente": {
        5: 0.65,
        6: 0.40,
        7: 0.06
    }
}

# 12. PROBABILIDADES DE COMPORTAMIENTO DE PAGO

# Orden de las probabilidades:
# puntual, tardio, pendiente

probabilidades_pago = {
    "comprometido": [0.85, 0.10, 0.05],
    "perdida_gradual": [0.50, 0.35, 0.15],
    "dificultades_economicas_horarias": [0.25, 0.50, 0.25],
    "riesgo_creciente": [0.10, 0.35, 0.55]
}

# Probabilidades específicas de pago para julio.
# Orden: puntual, tardío, pendiente.

probabilidades_pago_julio = {
    "comprometido": [0.40, 0.30, 0.30],
    "perdida_gradual": [0.15, 0.25, 0.60],
    "dificultades_economicas_horarias": [0.10, 0.25, 0.65],
    "riesgo_creciente": [0.05, 0.10, 0.85]
}

# Ajustes según el comportamiento del mes anterior.
# Los valores representan puntos porcentuales.

ajustes_pago = {
    "puntual": [0.05, -0.03, -0.02],
    "tardio": [-0.03, 0.02, 0.01],
    "pendiente": [-0.05, 0.02, 0.03]
}

# Períodos de generación de pagos.
periodos_pago = [
    (5, 2026),
    (6, 2026),
    (7, 2026)
]

# 13. PERÍODO DE GENERACIÓN DE ASISTENCIAS

FECHA_INICIO_ASISTENCIAS = pd.Timestamp("2026-05-02")
FECHA_FIN_ASISTENCIAS = pd.Timestamp("2026-07-31")

DIAS_SEMANA_VALIDOS = [0, 1, 2, 3, 4, 5]

# 14. GENERAR CALENDARIO DE ASISTENCIAS

fechas_asistencias = pd.date_range(
    start=FECHA_INICIO_ASISTENCIAS,
    end=FECHA_FIN_ASISTENCIAS,
    freq="D"
)

fechas_asistencias = [
    fecha
    for fecha in fechas_asistencias
    if fecha.weekday() in DIAS_SEMANA_VALIDOS
]

# 15. ALMACENAMIENTO DE REGISTROS DE ASISTENCIA

registros_asistencias = []

id_asistencia = 1

# 16. GENERAR ASISTENCIAS DE CLASES PROGRAMADAS

for alumno in alumnos.itertuples(index=False):

    id_alumno = alumno.id_alumno
    id_disciplina = alumno.id_disciplina

    # Gimnasio y Boxeo se procesarán por separado
    if id_disciplina in [1, 8]:
        continue

    # Obtener perfil y días fijos del alumno
    perfil = perfil_por_alumno[id_alumno]
    dias_clase = dias_clase_por_alumno[id_alumno]

    # Recorrer las fechas disponibles
    for fecha in fechas_asistencias:

        if fecha.weekday() in dias_clase:

            mes = fecha.month

            probabilidad = probabilidades_asistencia_clases[
                perfil
            ][mes]

            if rng.random() < probabilidad:
                estado = "presente"
            else:
                estado = "ausente"

            registros_asistencias.append({
                "id_asistencia": id_asistencia,
                "id_alumno": id_alumno,
                "fecha": fecha.strftime("%d-%m-%Y"),
                "estado": estado
            })

            id_asistencia += 1

# 17. AGRUPAR FECHAS EN BLOQUES SEMANALES

bloques_semanales = {}

for fecha in fechas_asistencias:

    inicio_semana = fecha - pd.Timedelta(
        days=fecha.weekday()
    )

    clave = (fecha.year, fecha.month, inicio_semana)

    if clave not in bloques_semanales:
        bloques_semanales[clave] = []

    bloques_semanales[clave].append(fecha)

# 18. GENERAR ACCESOS DE GIMNASIO Y BOXEO

for alumno in alumnos.itertuples(index=False):

    id_alumno = alumno.id_alumno
    id_disciplina = alumno.id_disciplina

    # Procesar únicamente Gimnasio y Boxeo
    if id_disciplina not in [1, 8]:
        continue

    perfil = perfil_por_alumno[id_alumno]

    # Máximo de accesos por semana según disciplina
    if id_disciplina == 1:
        max_accesos = 5
    else:
        max_accesos = 3

    # Recorrer los bloques semanales
    for (anio, mes, inicio_semana), fechas_bloque in bloques_semanales.items():

        probabilidad = probabilidades_acceso_flexible[
            perfil
        ][mes]

        # Determinar si el alumno realiza al menos un acceso
        if rng.random() < probabilidad:

            maximo_disponible = min(
                max_accesos,
                len(fechas_bloque)
            )

            cantidad_accesos = rng.integers(
                1,
                maximo_disponible + 1
            )

            indices_elegidos = rng.choice(
                len(fechas_bloque),
                size=cantidad_accesos,
                replace=False
            )

            fechas_elegidas = [
                fechas_bloque[int(indice)]
                for indice in indices_elegidos
            ]
            

            for fecha in sorted(fechas_elegidas):

                registros_asistencias.append({
                    "id_asistencia": id_asistencia,
                    "id_alumno": id_alumno,
                    "fecha": fecha.strftime("%d-%m-%Y"),
                    "estado": "presente"
                })

                id_asistencia += 1

# 19. CONVERTIR REGISTROS DE ASISTENCIA EN DATAFRAME

asistencias = pd.DataFrame(
    registros_asistencias,
    columns=[
        "id_asistencia",
        "id_alumno",
        "fecha",
        "estado"
    ]
)


print("\nRESUMEN DE ASISTENCIAS GENERADAS")
print("------------------------------------")
print(f"Total de registros: {len(asistencias)}")
print(f"Presentes: {(asistencias['estado'] == 'presente').sum()}")
print(f"Ausentes: {(asistencias['estado'] == 'ausente').sum()}")

# 20. VALIDAR REGISTROS DE ASISTENCIA

# Comprobar que no existan registros duplicados
assert asistencias["id_asistencia"].is_unique, \
    "ERROR: Hay identificadores de asistencia duplicados."

assert not asistencias.duplicated(
    subset=["id_alumno", "fecha"]
).any(), "ERROR: Un alumno tiene más de un registro en la misma fecha."

# Comprobar que todos los alumnos existan
assert asistencias["id_alumno"].isin(
    alumnos["id_alumno"]
).all(), "ERROR: Hay asistencias de alumnos inexistentes."

# Comprobar estados permitidos
assert asistencias["estado"].isin(
    ["presente", "ausente"]
).all(), "ERROR: Hay estados de asistencia no permitidos."

# Comprobar fechas
fechas_validas = pd.to_datetime(
    asistencias["fecha"],
    format="%d-%m-%Y"
)

assert (
    (fechas_validas >= FECHA_INICIO_ASISTENCIAS) &
    (fechas_validas <= FECHA_FIN_ASISTENCIAS)
).all(), "ERROR: Hay fechas fuera del período establecido."

# Comprobar que no existan domingos
assert (
    fechas_validas.dt.day_of_week != 6
).all(), "ERROR: Hay asistencias registradas los domingos."

# Comprobar que Gimnasio y Boxeo no tengan ausencias
disciplinas_asistencia = asistencias.merge(
    alumnos[["id_alumno", "id_disciplina"]],
    on="id_alumno",
    how="left"
)

assert not (
    disciplinas_asistencia["id_disciplina"].isin([1, 8]) &
    (disciplinas_asistencia["estado"] == "ausente")
).any(), "ERROR: Gimnasio o Boxeo tienen ausencias registradas."

print("\nVALIDACIONES DE ASISTENCIAS SUPERADAS")

# 21. VALIDAR CALENDARIO DE CLASES PROGRAMADAS

for alumno in alumnos.itertuples(index=False):

    id_alumno = alumno.id_alumno
    id_disciplina = alumno.id_disciplina

    # Solo disciplinas con clases programadas
    if id_disciplina in [1, 8]:
        continue

    dias_clase = dias_clase_por_alumno[id_alumno]

    fechas_esperadas = [
        fecha
        for fecha in fechas_asistencias
        if fecha.weekday() in dias_clase
    ]

    cantidad_esperada = len(fechas_esperadas)

    cantidad_generada = (
        asistencias["id_alumno"] == id_alumno
    ).sum()

    assert cantidad_generada == cantidad_esperada, (
        f"ERROR: El alumno {id_alumno} "
        "no tiene todos sus registros de clase."
    )

print("Calendario de clases programadas validado correctamente.")

# 22. VALIDAR LÍMITES DE ACCESOS FLEXIBLES

accesos_flexibles = asistencias.merge(
    alumnos[["id_alumno", "id_disciplina"]],
    on="id_alumno",
    how="left"
)

accesos_flexibles = accesos_flexibles[
    accesos_flexibles["id_disciplina"].isin([1, 8])
].copy()

accesos_flexibles["fecha_convertida"] = pd.to_datetime(
    accesos_flexibles["fecha"],
    format="%d-%m-%Y"
)

accesos_flexibles["mes"] = (
    accesos_flexibles["fecha_convertida"].dt.month
)

accesos_flexibles["inicio_semana"] = (
    accesos_flexibles["fecha_convertida"]
    - pd.to_timedelta(
        accesos_flexibles["fecha_convertida"].dt.day_of_week,
        unit="D"
    )
)

accesos_por_semana = accesos_flexibles.groupby(
    ["id_alumno", "mes", "inicio_semana"]
).size()

for (id_alumno, mes, inicio_semana), cantidad in accesos_por_semana.items():

    id_disciplina = alumnos.loc[
        alumnos["id_alumno"] == id_alumno,
        "id_disciplina"
    ].iloc[0]

    maximo = 5 if id_disciplina == 1 else 3

    assert cantidad <= maximo, (
        f"ERROR: El alumno {id_alumno} "
        "supera el máximo de accesos permitidos."
    )

print("Límites de accesos flexibles validados correctamente.")


# 23. GENERAR PAGOS

registros_pagos = []

id_pago = 1

for alumno in alumnos.itertuples(index=False):

    id_alumno = alumno.id_alumno
    perfil = perfil_por_alumno[id_alumno]

    # Guardar el comportamiento del mes anterior.
    comportamiento_anterior = None

    for mes, anio in periodos_pago:

        # Seleccionar probabilidades según el período.
        if mes == 7:

            probabilidades_mes = np.array(
                probabilidades_pago_julio[perfil],
                dtype=float
            )

        else:

            probabilidades_mes = np.array(
                probabilidades_pago[perfil],
                dtype=float
            )

        # Aplicar ajustes según el comportamiento anterior.
        if comportamiento_anterior is not None:

            probabilidades_mes += np.array(
                ajustes_pago[comportamiento_anterior],
                dtype=float
            )

        # Comprobar que las probabilidades sean válidas.
        assert np.all(probabilidades_mes >= 0)
        assert np.all(probabilidades_mes <= 1)
        assert np.isclose(probabilidades_mes.sum(), 1.0)

        # Determinar el comportamiento del mes.
        comportamiento = rng.choice(
            ["puntual", "tardio", "pendiente"],
            p=probabilidades_mes
        )

        # Fecha de vencimiento: día 10.
        fecha_vencimiento = pd.Timestamp(
            year=anio,
            month=mes,
            day=10
        )

        # Determinar el último día del mes.
        ultimo_dia = (
            fecha_vencimiento
            + pd.offsets.MonthEnd(0)
        ).day

        fecha_pago = None

        if comportamiento == "puntual":

            # Pago entre el día 1 y el día 10.
            dia_pago = int(rng.integers(1, 11))

            fecha_pago = pd.Timestamp(
                year=anio,
                month=mes,
                day=dia_pago
            )

            estado = "pagado"

        elif comportamiento == "tardio":

            # Elegir uniformemente uno de los tres tipos
            # de demora aprobados.
            tipo_demora = rng.choice([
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
                rng.integers(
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

            # El alumno no realizó el pago durante el mes.
            estado = "pendiente"

        registros_pagos.append({
            "id_pago": id_pago,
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

        # Determinar el comportamiento que influirá
        # en el siguiente mes.
        if estado == "pendiente":
            comportamiento_anterior = "pendiente"

        elif fecha_pago <= fecha_vencimiento:
            comportamiento_anterior = "puntual"

        else:
            comportamiento_anterior = "tardio"

        id_pago += 1


# Convertir registros en DataFrame.

pagos = pd.DataFrame(
    registros_pagos,
    columns=[
        "id_pago",
        "id_alumno",
        "periodo",
        "fecha_vencimiento",
        "fecha_pago",
        "estado"
    ]
)

print("\nRESUMEN DE PAGOS GENERADOS")
print("------------------------------------")
print(f"Total de registros: {len(pagos)}")
print("Distribución de estados:")
print(pagos["estado"].value_counts())
print("\nDistribución por período:")
print(pagos["periodo"].value_counts().sort_index())


# 24. VALIDAR PAGOS

# Cantidad total de registros.
assert len(pagos) == CANTIDAD_ALUMNOS * 3

# Identificadores únicos.
assert pagos["id_pago"].is_unique

# Todos los alumnos deben existir.
assert pagos["id_alumno"].isin(
    alumnos["id_alumno"]
).all()

# Cada alumno debe tener exactamente tres pagos.
assert (
    pagos.groupby("id_alumno").size() == 3
).all()

# No debe haber períodos duplicados por alumno.
assert not pagos.duplicated(
    subset=["id_alumno", "periodo"]
).any()

# Comprobar períodos.
assert set(pagos["periodo"].unique()) == {
    "05-2026",
    "06-2026",
    "07-2026"
}

# Cada período debe tener 5.000 registros.
assert (
    pagos["periodo"].value_counts() == CANTIDAD_ALUMNOS
).all()

# Comprobar estados permitidos.
assert pagos["estado"].isin(
    ["pagado", "pendiente"]
).all()

# Convertir fechas para realizar las validaciones.
fechas_vencimiento = pd.to_datetime(
    pagos["fecha_vencimiento"],
    format="%d-%m-%Y"
)

fechas_pago = pd.to_datetime(
    pagos["fecha_pago"],
    format="%d-%m-%Y",
    errors="coerce"
)

# Todos los vencimientos deben ser el día 10.
assert (
    fechas_vencimiento.dt.day == 10
).all()

# Los pagos pendientes no deben tener fecha de pago.
assert fechas_pago[pagos["estado"] == "pendiente"].isna().all()

# Los pagos realizados deben tener fecha de pago.
assert fechas_pago[pagos["estado"] == "pagado"].notna().all()

# Validar fechas y demoras de cada pago.
for indice, fila in pagos.iterrows():

    mes, anio = map(int, fila["periodo"].split("-"))

    fecha_vencimiento = fechas_vencimiento.loc[indice]

    # El vencimiento debe corresponder al período.
    assert (
        fecha_vencimiento.month == mes and
        fecha_vencimiento.year == anio
    )

    if fila["estado"] == "pendiente":
        continue

    fecha = fechas_pago.loc[indice]

    # La fecha de pago debe pertenecer al período.
    assert fecha.month == mes and fecha.year == anio

    if fecha <= fecha_vencimiento:

        # Pago puntual: días 1 al 10.
        assert 1 <= fecha.day <= 10

    else:

        # Pago tardío: días 11 en adelante.
        demora = (fecha - fecha_vencimiento).days

        assert demora >= 1

        # Verificar los intervalos aprobados.
        assert (
            1 <= demora <= 5 or
            6 <= demora <= 10 or
            demora >= 11
        )

print("\nVALIDACIONES DE PAGOS SUPERADAS")
print("------------------------------------")
print("Cantidad de registros:", len(pagos))
print("Cantidad de alumnos:", pagos["id_alumno"].nunique())
print("Períodos:", sorted(pagos["periodo"].unique()))

# 25. VALIDAR PERFILES Y PLANIFICACIÓN

assert len(perfil_por_alumno) == CANTIDAD_ALUMNOS

assert len(dias_clase_por_alumno) == (
    alumnos["id_disciplina"].isin([2, 3, 4, 5, 6, 7, 9]).sum()
)

# Comprobar que Gimnasio y Boxeo no tengan días de clase.
for alumno in alumnos.itertuples(index=False):
    if alumno.id_disciplina in [1, 8]:
        assert alumno.id_alumno not in dias_clase_por_alumno

# Comprobar que los días asignados sean válidos.
for dias in dias_clase_por_alumno.values():
    assert len(dias) in [2, 3]
    assert len(set(dias)) == len(dias)
    assert all(dia in dias_semana for dia in dias)


print("\nDistribución de perfiles internos:")
print(pd.Series(perfiles_asignados).value_counts().sort_index())

print("\nCantidad de alumnos con días fijos de clase:")
print(len(dias_clase_por_alumno))

print("\nDistribución de clases semanales:")
print(
    pd.Series([
        len(dias)
        for dias in dias_clase_por_alumno.values()
    ]).value_counts().sort_index()
)

# Comprobar distribución de clases de Pilates

alumnos_pilates = alumnos[
    alumnos["id_disciplina"] == 2
]["id_alumno"]

clases_pilates = pd.Series([
    len(dias_clase_por_alumno[id_alumno])
    for id_alumno in alumnos_pilates
])

print("\nDistribución de clases semanales en Pilates:")
print(clases_pilates.value_counts().sort_index())

# 26. VALIDAR ALUMNOS

assert len(alumnos) == 5000
assert alumnos["id_alumno"].is_unique
assert alumnos["nombre_alumno"].is_unique
assert alumnos["id_disciplina"].isin(ids_disciplinas).all()
assert alumnos["antiguedad_meses"].between(1, 60).all()
assert not alumnos.isnull().any().any()


# 27. GUARDAR ARCHIVOS CSV

# Guardar archivo CSV
asistencias.to_csv(
    RUTA_ASISTENCIAS,
    index=False,
    encoding="utf-8"
)

alumnos.to_csv(
    RUTA_ALUMNOS,
    index=False,
    encoding="utf-8"
)

pagos.to_csv(
    RUTA_PAGOS,
    index=False,
    encoding="utf-8"
)

print("GENERACIÓN DE ALUMNOS COMPLETADA")
print("--------------------------------")
print("Cantidad de alumnos:", len(alumnos))
print("Nombres completos únicos:", alumnos["nombre_alumno"].nunique())
print("Identificadores únicos:", alumnos["id_alumno"].nunique())
print("Antigüedad mínima:", alumnos["antiguedad_meses"].min())
print("Antigüedad máxima:", alumnos["antiguedad_meses"].max())

print("\nDistribución por disciplina:")
print(
    alumnos["id_disciplina"]
    .value_counts()
    .sort_index()
)