# carga, limpia y divide el dataset; tambien valida los datos de un alumno nuevo

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (CLASE_RIESGO, NOMBRES_CLASE, OBJETIVO, PROPORCION_PRUEBA, RANGOS,
                    SEMILLA, VARIABLES, VARIABLES_DECIMALES)

COLUMNAS = ["StudentID"] + list(RANGOS.keys())


class ErrorDatos(Exception):
    """Error cuando los datos no tienen el formato esperado."""


# regla oficial del dataset: GPA -> clase (0=A ... 4=F)
def clase_desde_gpa(gpa):
    if gpa >= 3.5:
        return 0
    if gpa >= 3.0:
        return 1
    if gpa >= 2.5:
        return 2
    if gpa >= 2.0:
        return 3
    return CLASE_RIESGO


def cargar_datos(ruta):
    try:
        datos = pd.read_csv(ruta)
    except FileNotFoundError:
        raise ErrorDatos("no existe el archivo " + str(ruta))

    faltantes = [c for c in COLUMNAS if c not in datos.columns]
    if faltantes:
        raise ErrorDatos("faltan columnas: " + ", ".join(faltantes))
    for columna in COLUMNAS:
        if not pd.api.types.is_numeric_dtype(datos[columna]):
            raise ErrorDatos("la columna " + columna + " tiene texto en lugar de numeros")
    return datos


# quita filas con problemas y devuelve (datos_limpios, reporte)
def limpiar_datos(datos):
    reporte = {"filas_originales": len(datos)}

    reporte["filas_con_nulos"] = int(datos.isna().any(axis=1).sum())
    datos = datos.dropna()

    reporte["ids_repetidos"] = int(datos.duplicated("StudentID").sum())
    datos = datos.drop_duplicates("StudentID")

    fuera_de_rango = pd.Series(False, index=datos.index)
    for columna, (minimo, maximo) in RANGOS.items():
        fuera_de_rango |= (datos[columna] < minimo) | (datos[columna] > maximo)
    reporte["filas_fuera_de_rango"] = int(fuera_de_rango.sum())
    datos = datos[~fuera_de_rango]

    # la clase debe coincidir con la regla del GPA; si no, la etiqueta es ruido
    inconsistentes = datos["GPA"].apply(clase_desde_gpa) != datos[OBJETIVO]
    reporte["etiquetas_inconsistentes"] = int(inconsistentes.sum())
    datos = datos[~inconsistentes].copy()

    datos[OBJETIVO] = datos[OBJETIVO].astype(int)
    reporte["filas_finales"] = len(datos)
    conteo = datos[OBJETIVO].value_counts().sort_index()
    reporte["alumnos_por_clase"] = {NOMBRES_CLASE[c]: int(n) for c, n in conteo.items()}
    return datos, reporte


# 80 % entrenamiento / 20 % prueba, con la misma proporcion de clases en ambos
def dividir(datos):
    return train_test_split(datos[VARIABLES], datos[OBJETIVO], test_size=PROPORCION_PRUEBA,
                            stratify=datos[OBJETIVO], random_state=SEMILLA)


# revisa los datos de un alumno nuevo; si algo esta mal lanza ErrorDatos
def validar_alumno(alumno):
    errores = []
    for variable in VARIABLES:
        if variable not in alumno:
            errores.append("falta " + variable)
            continue
        valor = alumno[variable]
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            errores.append(variable + " debe ser un numero")
            continue
        minimo, maximo = RANGOS[variable]
        if valor < minimo or valor > maximo:
            errores.append(f"{variable}={valor} fuera de rango [{minimo}, {maximo}]")
        elif variable not in VARIABLES_DECIMALES and valor != int(valor):
            errores.append(f"{variable}={valor} debe ser entero")
    if errores:
        raise ErrorDatos("; ".join(errores))
    return pd.DataFrame([{v: alumno[v] for v in VARIABLES}])
