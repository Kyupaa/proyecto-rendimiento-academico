# configuracion del proyecto: todo lo que se puede ajustar esta aqui

ARCHIVO_DATOS = "datos/Student_performance_data.csv"
CARPETA_RESULTADOS = "resultados"

SEMILLA = 40           # semilla fija para que los resultados se repitan
PROPORCION_PRUEBA = 0.2  # 20 % de los datos se guarda para la evaluacion final
PLIEGUES = 5             # pliegues de la validacion cruzada

# variables que usa el modelo (entradas)
# NO se usan: StudentID (identificador), GPA (define la clase: seria hacer trampa)
# ni Gender / Ethnicity (sensibles; solo se usan para auditar sesgos)
VARIABLES = ["Age", "ParentalEducation", "StudyTimeWeekly", "Absences", "Tutoring",
             "ParentalSupport", "Extracurricular", "Sports", "Music", "Volunteering"]
VARIABLES_SENSIBLES = ["Gender", "Ethnicity"]
OBJETIVO = "GradeClass"

# rango valido de cada columna (minimo, maximo), segun la ficha del dataset
RANGOS = {
    "Age": (15, 18), "Gender": (0, 1), "Ethnicity": (0, 3), "ParentalEducation": (0, 4),
    "StudyTimeWeekly": (0, 20), "Absences": (0, 29), "Tutoring": (0, 1),
    "ParentalSupport": (0, 4), "Extracurricular": (0, 1), "Sports": (0, 1),
    "Music": (0, 1), "Volunteering": (0, 1), "GPA": (0, 4), "GradeClass": (0, 4),
}
# la unica variable de entrada que puede tener decimales; las demas son enteras
VARIABLES_DECIMALES = ["StudyTimeWeekly"]

NOMBRES_CLASE = {0: "A", 1: "B", 2: "C", 3: "D", 4: "F"}
CLASE_RIESGO = 4  # F = reprueba

# objetivo medible (se revisa en el conjunto de prueba)
META_F1_MACRO = 0.60
META_RECALL_F = 0.85

# casos representativos (incluye casos limite y una entrada invalida)
CASOS = [
    {"nombre": "Alumno constante", "esperado": "A",
     "datos": {"Age": 16, "ParentalEducation": 3, "StudyTimeWeekly": 18.0, "Absences": 1,
               "Tutoring": 1, "ParentalSupport": 4, "Extracurricular": 1, "Sports": 0,
               "Music": 1, "Volunteering": 0}},
    {"nombre": "Alumno en riesgo", "esperado": "F",
     "datos": {"Age": 17, "ParentalEducation": 1, "StudyTimeWeekly": 2.0, "Absences": 25,
               "Tutoring": 0, "ParentalSupport": 0, "Extracurricular": 0, "Sports": 0,
               "Music": 0, "Volunteering": 0}},
    {"nombre": "Alumno intermedio", "esperado": "C o D",
     "datos": {"Age": 16, "ParentalEducation": 2, "StudyTimeWeekly": 10.0, "Absences": 10,
               "Tutoring": 0, "ParentalSupport": 2, "Extracurricular": 0, "Sports": 1,
               "Music": 0, "Volunteering": 0}},
    {"nombre": "Limite: extremos (0 h, 29 faltas)", "esperado": "F",
     "datos": {"Age": 18, "ParentalEducation": 0, "StudyTimeWeekly": 0.0, "Absences": 29,
               "Tutoring": 0, "ParentalSupport": 0, "Extracurricular": 0, "Sports": 0,
               "Music": 0, "Volunteering": 0}},
    {"nombre": "Limite: estudia 20 h pero 22 faltas", "esperado": "dudoso",
     "datos": {"Age": 15, "ParentalEducation": 4, "StudyTimeWeekly": 20.0, "Absences": 22,
               "Tutoring": 1, "ParentalSupport": 4, "Extracurricular": 1, "Sports": 1,
               "Music": 1, "Volunteering": 1}},
    {"nombre": "Invalido: edad 30 y horas negativas", "esperado": "rechazo",
     "datos": {"Age": 30, "ParentalEducation": 2, "StudyTimeWeekly": -5.0, "Absences": 3,
               "Tutoring": 0, "ParentalSupport": 2, "Extracurricular": 0, "Sports": 0,
               "Music": 0, "Volunteering": 0}},
]
