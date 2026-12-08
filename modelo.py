# aprendizaje supervisado: lineas base, modelos candidatos, evaluacion y auditoria de sesgos

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import CLASE_RIESGO, NOMBRES_CLASE, PLIEGUES, SEMILLA

CLASES = [0, 1, 2, 3, 4]


# ---------- lineas base (sin IA) ----------

class ReglaFaltas:
    """Linea base hecha a mano: 'entre mas faltas, peor calificacion'.
    Calcula el promedio de faltas de cada clase y asigna la clase con el promedio mas cercano."""

    def fit(self, X, y):
        self.promedios = {c: X.loc[y == c, "Absences"].mean() for c in CLASES}
        return self

    def predict(self, X):
        predicciones = []
        for faltas in X["Absences"]:
            mas_cercana = min(CLASES, key=lambda c: abs(self.promedios[c] - faltas))
            predicciones.append(mas_cercana)
        return np.array(predicciones)


def lineas_base():
    return {
        "base_clase_mas_comun": DummyClassifier(strategy="most_frequent"),
        "base_regla_faltas": ReglaFaltas(),
    }


# ---------- modelos de IA ----------
# class_weight="balanced" da mas peso a las clases con pocos alumnos (A y B)

def modelos_candidatos():
    return {
        "regresion_logistica": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
        "arbol_decision": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEMILLA),
        "bosque_aleatorio": RandomForestClassifier(
            n_estimators=100, max_depth=10, class_weight="balanced", random_state=SEMILLA),
    }


# validacion cruzada SOLO con datos de entrenamiento; devuelve {modelo: (promedio, desviacion)}
def validacion_cruzada(X_ent, y_ent):
    pliegues = StratifiedKFold(PLIEGUES, shuffle=True, random_state=SEMILLA)
    resultados = {}
    for nombre, modelo in modelos_candidatos().items():
        puntajes = cross_val_score(modelo, X_ent, y_ent, cv=pliegues, scoring="f1_macro")
        resultados[nombre] = (round(puntajes.mean(), 4), round(puntajes.std(), 4))
    return resultados


# ---------- evaluacion ----------

def evaluar(y_real, y_pred):
    return {
        "exactitud": round(accuracy_score(y_real, y_pred), 4),
        "f1_macro": round(f1_score(y_real, y_pred, average="macro", zero_division=0), 4),
        # de los alumnos que SI reprueban (F), cuantos detecta el sistema
        "recall_F": round(recall_score(y_real, y_pred, labels=[CLASE_RIESGO],
                                       average="macro", zero_division=0), 4),
    }


def matriz_confusion(y_real, y_pred):
    return confusion_matrix(y_real, y_pred, labels=CLASES)


# revisa si el modelo se equivoca mas con algun grupo (estas variables NO entran al modelo)
def auditoria_sesgos(datos_prueba, y_real, y_pred, variables_sensibles):
    auditoria = {}
    y_real = np.array(y_real)
    for variable in variables_sensibles:
        grupos = {}
        for valor in sorted(datos_prueba[variable].unique()):
            mascara = (datos_prueba[variable] == valor).values
            grupos[str(int(valor))] = {
                "alumnos": int(mascara.sum()),
                "exactitud": round(accuracy_score(y_real[mascara], y_pred[mascara]), 4),
            }
        exactitudes = [g["exactitud"] for g in grupos.values()]
        auditoria[variable] = {"grupos": grupos,
                               "brecha": round(max(exactitudes) - min(exactitudes), 4)}
    return auditoria


# ---------- prediccion de un alumno ----------

def predecir_alumno(modelo, fila):
    clase = int(modelo.predict(fila)[0])
    probabilidades = modelo.predict_proba(fila)[0]
    return {
        "clase": NOMBRES_CLASE[clase],
        "en_riesgo": clase == CLASE_RIESGO,
        "probabilidades": {NOMBRES_CLASE[int(c)]: round(float(p), 3)
                           for c, p in zip(modelo.classes_, probabilidades)},
    }
