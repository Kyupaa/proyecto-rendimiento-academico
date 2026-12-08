# usa el modelo entrenado para predecir la clase (A-F) de un alumno nuevo
# primero hay que correr: python entrenar.py
# uso: python predecir.py   (pide los datos por teclado; Enter = valor por defecto)

import os
import sys

import joblib

from datos import ErrorDatos, validar_alumno
from modelo import predecir_alumno

RAIZ = os.path.dirname(os.path.abspath(__file__))

# columna del dataset -> (pregunta, valor por defecto)
PREGUNTAS = {
    "Age": ("Edad (15-18)", 16),
    "ParentalEducation": ("Estudios de los padres (0 ninguno ... 4 posgrado)", 2),
    "StudyTimeWeekly": ("Horas de estudio por semana (0-20)", 10),
    "Absences": ("Faltas en el ciclo (0-29)", 10),
    "Tutoring": ("Recibe tutoria (0 no / 1 si)", 0),
    "ParentalSupport": ("Apoyo de los padres (0 ninguno ... 4 muy alto)", 2),
    "Extracurricular": ("Actividades extracurriculares (0/1)", 0),
    "Sports": ("Deportes (0/1)", 0),
    "Music": ("Musica (0/1)", 0),
    "Volunteering": ("Voluntariado (0/1)", 0),
}


def leer_numero(texto):
    try:
        return float(texto)
    except ValueError:
        return texto  # se deja como texto para que validar_alumno lo rechace


def main():
    ruta_modelo = os.path.join(RAIZ, "resultados", "modelo.joblib")
    if not os.path.exists(ruta_modelo):
        print("No hay modelo entrenado. Corre primero: python entrenar.py")
        sys.exit(1)
    modelo = joblib.load(ruta_modelo)

    print("Datos del alumno (Enter = valor por defecto)")
    alumno = {}
    for columna, (pregunta, defecto) in PREGUNTAS.items():
        texto = input(f"  {pregunta} [{defecto}]: ").strip()
        alumno[columna] = leer_numero(texto) if texto else defecto

    try:
        resultado = predecir_alumno(modelo, validar_alumno(alumno))
    except ErrorDatos as error:
        print("Entrada invalida: " + str(error))
        sys.exit(2)

    print(f"\nClase predicha: {resultado['clase']}")
    if resultado["en_riesgo"]:
        print("ALERTA: riesgo de reprobar. Se recomienda canalizar a tutoria.")
    print("Probabilidad de cada clase:")
    for clase, p in resultado["probabilidades"].items():
        print(f"  {clase}: {p:.2f} " + "#" * int(p * 30))


if __name__ == "__main__":
    main()
