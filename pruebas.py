# pruebas automaticas del proyecto
# uso: python -m unittest pruebas -v

import os
import tempfile
import unittest

import pandas as pd

import config
from datos import ErrorDatos, cargar_datos, clase_desde_gpa, dividir, limpiar_datos, validar_alumno
from entrenar import ejecutar
from modelo import predecir_alumno

RAIZ = os.path.dirname(os.path.abspath(__file__))
RUTA_DATOS = os.path.join(RAIZ, config.ARCHIVO_DATOS)


def alumno_valido():
    return dict(config.CASOS[2]["datos"])  # alumno intermedio


class PruebasDatos(unittest.TestCase):
    def test_archivo_inexistente(self):
        with self.assertRaises(ErrorDatos):
            cargar_datos("no_existe.csv")

    def test_falta_una_columna(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = os.path.join(carpeta, "malo.csv")
            pd.read_csv(RUTA_DATOS).drop(columns=["Absences"]).to_csv(ruta, index=False)
            with self.assertRaises(ErrorDatos):
                cargar_datos(ruta)

    def test_regla_gpa_en_las_fronteras(self):
        self.assertEqual(clase_desde_gpa(3.5), 0)
        self.assertEqual(clase_desde_gpa(3.49), 1)
        self.assertEqual(clase_desde_gpa(1.99), 4)

    def test_limpieza_quita_etiquetas_inconsistentes(self):
        datos, reporte = limpiar_datos(cargar_datos(RUTA_DATOS))
        self.assertEqual(reporte["etiquetas_inconsistentes"], 168)
        self.assertEqual(len(datos), 2224)

    def test_no_hay_fuga_ni_variables_sensibles(self):
        for prohibida in ["GPA", "GradeClass", "StudentID", "Gender", "Ethnicity"]:
            self.assertNotIn(prohibida, config.VARIABLES)

    def test_entrenamiento_y_prueba_no_se_mezclan(self):
        datos, _ = limpiar_datos(cargar_datos(RUTA_DATOS))
        X_ent, X_prueba, _, _ = dividir(datos)
        self.assertEqual(len(set(X_ent.index) & set(X_prueba.index)), 0)


class PruebasValidacion(unittest.TestCase):
    def test_alumno_valido(self):
        self.assertEqual(len(validar_alumno(alumno_valido())), 1)

    def test_bordes_exactos_son_validos(self):
        alumno = alumno_valido()
        alumno.update({"Age": 18, "Absences": 0, "StudyTimeWeekly": 20.0})
        validar_alumno(alumno)  # no debe lanzar error

    def test_fuera_de_rango(self):
        alumno = alumno_valido()
        alumno["Absences"] = 30
        with self.assertRaises(ErrorDatos):
            validar_alumno(alumno)

    def test_texto_en_lugar_de_numero(self):
        alumno = alumno_valido()
        alumno["StudyTimeWeekly"] = "diez"
        with self.assertRaises(ErrorDatos):
            validar_alumno(alumno)

    def test_decimal_en_variable_entera(self):
        alumno = alumno_valido()
        alumno["Tutoring"] = 0.5
        with self.assertRaises(ErrorDatos):
            validar_alumno(alumno)


class PruebasModelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.carpeta = tempfile.TemporaryDirectory()
        cls.metricas = ejecutar(cls.carpeta.name, mostrar=False)
        import joblib
        cls.modelo = joblib.load(os.path.join(cls.carpeta.name, "modelo.joblib"))

    @classmethod
    def tearDownClass(cls):
        cls.carpeta.cleanup()

    def predecir(self, alumno):
        return predecir_alumno(self.modelo, validar_alumno(alumno))

    def test_supera_a_las_lineas_base(self):
        prueba = self.metricas["prueba"]
        elegido = prueba[self.metricas["modelo_elegido"]]["f1_macro"]
        self.assertGreater(elegido, prueba["base_clase_mas_comun"]["f1_macro"])
        self.assertGreater(elegido, prueba["base_regla_faltas"]["f1_macro"])

    def test_cumple_objetivo_medible(self):
        self.assertTrue(self.metricas["cumple_objetivo"])

    def test_casos_representativos(self):
        self.assertEqual(self.predecir(config.CASOS[0]["datos"])["clase"], "A")
        self.assertTrue(self.predecir(config.CASOS[1]["datos"])["en_riesgo"])
        self.assertTrue(self.predecir(config.CASOS[3]["datos"])["en_riesgo"])
        with self.assertRaises(ErrorDatos):
            self.predecir(config.CASOS[5]["datos"])

    def test_probabilidades_suman_uno(self):
        probabilidades = self.predecir(alumno_valido())["probabilidades"]
        self.assertAlmostEqual(sum(probabilidades.values()), 1.0, places=2)

    def test_mas_faltas_no_mejora_la_clase(self):
        # con todo lo demas igual, faltar mas nunca debe dar mejor calificacion
        orden = {"A": 0, "B": 1, "C": 2, "D": 3, "F": 4}
        alumno = alumno_valido()
        anterior = 0
        for faltas in range(0, 30, 3):
            alumno["Absences"] = faltas
            actual = orden[self.predecir(alumno)["clase"]]
            self.assertGreaterEqual(actual, anterior)
            anterior = actual

    def test_resultados_reproducibles(self):
        with tempfile.TemporaryDirectory() as carpeta:
            otra = ejecutar(carpeta, mostrar=False)
        self.assertEqual(otra["prueba"], self.metricas["prueba"])

    def test_archivos_generados(self):
        for archivo in ["modelo.joblib", "metricas.json", "resumen.txt",
                        "matriz_confusion.png", "comparacion_modelos.png"]:
            self.assertTrue(os.path.exists(os.path.join(self.carpeta.name, archivo)))


if __name__ == "__main__":
    unittest.main()
