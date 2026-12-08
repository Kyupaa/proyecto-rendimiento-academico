# Predicción del rendimiento académico con aprendizaje supervisado

Proyecto final de **Fundamentos de Inteligencia Artificial**. El sistema recibe 10 datos de un alumno de bachillerato (horas de estudio, faltas, tutoría, apoyo de los padres, etc.) y predice su calificación final (**A, B, C, D o F**). Si predice F, lanza una **alerta** para que el tutor lo atienda a tiempo.

## Cumplimiento de los requisitos mínimos

| Requisito | Dónde se cubre |
|---|---|
| Problema, contexto, usuario y objetivo medible | Sección 1 |
| Datos: procedencia, variables, tamaño, calidad, permisos, info sensible | Sección 2 |
| Paradigma seleccionado y justificado | Sección 3 |
| Prototipo funcional y cómo ejecutarlo | Sección 4, `entrenar.py`, `predecir.py` |
| Línea base de comparación | Sección 5 (dos líneas base) |
| Evaluación con métricas y datos no usados en el ajuste | Sección 5 (20 % de prueba, separado al inicio) |
| Al menos 3 casos representativos, incluidos casos límite | Sección 6 (6 casos) y `pruebas.py` (18 pruebas) |
| Errores, limitaciones, riesgos, sesgos y mitigación | Secciones 7 y 8 |
| Código, dependencias, instrucciones y evidencia | Sección 4, `requirements.txt`, carpeta `resultados/` |

---

## 1. Problema, usuario y objetivo

**Problema.** Cuando un alumno reprueba, ya es tarde para ayudarlo. Los tutores no alcanzan a revisar a cada alumno a detalle y necesitan una señal temprana de a quién atender primero.

**Usuario beneficiario.** Tutores y orientadores de bachillerato y, de forma indirecta, los alumnos en riesgo.

**Entrada → salida.** 10 datos del alumno → clase predicha (A–F), probabilidad de cada clase y alerta si la clase es F.

**Objetivo medible** (en el conjunto de prueba):

| Métrica | Meta | Resultado |
|---|---|---|
| F1 macro (las 5 clases pesan igual) | ≥ 0.60 | **0.683** ✅ |
| Recall de F (de los que reprueban, cuántos detecta) | ≥ 0.85 | **0.878** ✅ |

## 2. Datos

| Aspecto | Detalle |
|---|---|
| Procedencia | *Students Performance Dataset*, de Rabie El Kharoua, publicado en Kaggle (también en OpenML, id 46255). |
| Naturaleza | **Sintético**: el autor indica que fue generado por computadora y que puede no reflejar datos reales. |
| Permisos | Licencia **CC BY 4.0**: se puede usar y compartir dando crédito al autor. |
| Tamaño | 2,392 alumnos × 15 columnas. Tras la limpieza quedan 2,224. |
| Entradas (10) | `Age` (15–18), `ParentalEducation` (0–4), `StudyTimeWeekly` (0–20 h), `Absences` (0–29), `Tutoring` (0/1), `ParentalSupport` (0–4), `Extracurricular`, `Sports`, `Music`, `Volunteering` (0/1) |
| Salida | `GradeClass`: 0=A (GPA ≥ 3.5), 1=B (≥ 3.0), 2=C (≥ 2.5), 3=D (≥ 2.0), 4=F (< 2.0) |
| Excluidas | `StudentID` (identificador); `GPA` (define la clase: usarla sería hacer trampa, *fuga de información*); `Gender` y `Ethnicity` (sensibles: solo se usan para auditar sesgos). |
| Desbalance | A 71 · B 229 · C 360 · D 375 · F 1,189. Por eso se mide con F1 macro y se usa `class_weight="balanced"`. |
| Información sensible | No hay nombres ni contactos. Género y etnia no entran al modelo. Al ser datos sintéticos, no hay personas reales expuestas. |

**Calidad.** `datos.py` revisa nulos, IDs repetidos, valores fuera de rango y que la clase coincida con el GPA. No hay nulos, repetidos ni valores fuera de rango, pero **168 filas tienen una clase que no corresponde a su GPA** (por ejemplo, GPA 3.13 marcado como D). Esas etiquetas son ruido y se descartan.

**División.** 80 % entrenamiento (1,779) y 20 % prueba (445), estratificada y con semilla fija (40). El modelo se elige con validación cruzada de 5 pliegues **solo sobre entrenamiento**; el conjunto de prueba se usa **una sola vez**, al final.

## 3. Paradigma: aprendizaje supervisado

Tenemos ejemplos **etiquetados** (alumnos con calificación conocida) y queremos aprender la relación *datos del alumno → clase* para aplicarla a alumnos nuevos. Eso es aprendizaje supervisado (clasificación multiclase).

| Alternativa | Por qué no |
|---|---|
| No supervisado | Agrupa alumnos, pero no predice una calificación y desperdicia las etiquetas. |
| Búsqueda / optimización | No hay un espacio de estados que explorar. |
| Por refuerzo | No hay un agente que actúe y reciba recompensas. |
| Aprendizaje profundo | Datos tabulares chicos (2,224 × 10); una red neuronal no aporta y es menos explicable. No hay imágenes, así que una CNN no aplica. |

Se comparan tres modelos: **regresión logística** (simple e interpretable), **árbol de decisión** (reglas si-entonces) y **bosque aleatorio** (muchos árboles juntos). Gana la regresión logística en validación cruzada (F1 macro 0.712 ± 0.024).

## 4. Instalación y ejecución

Requiere Python 3.10 o superior. Probado con Python 3.13, pandas 3.0, scikit-learn 1.9 y matplotlib 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

python entrenar.py                 # entrena, evalúa y guarda resultados (~3 s)
python predecir.py                 # predice un alumno nuevo (pide los datos por teclado)
python -m unittest pruebas -v      # 18 pruebas automáticas (~3 s)
```

**Estructura**

```
config.py      parámetros: semilla, variables, rangos, metas y casos de prueba
datos.py       carga, limpieza, división y validación de entradas
modelo.py      líneas base, modelos, evaluación y auditoría de sesgos
entrenar.py    programa principal (ejecuta todo el flujo)
predecir.py    usa el modelo guardado con un alumno nuevo
pruebas.py     pruebas automáticas
datos/         dataset original (CSV)
resultados/    se genera al ejecutar: modelo, métricas, gráficas y evidencia
```

**Evidencia de ejecución** (en `resultados/`): `resumen.txt` (salida de `entrenar.py`), `salida_pruebas.txt`, `salida_predecir.txt`, `metricas.json`, `matriz_confusion.png` y `comparacion_modelos.png`.

## 5. Líneas base y evaluación

Dos líneas base **sin IA**:

1. **Clase más común:** siempre predice F. Muestra que la exactitud sola engaña cuando los datos están desbalanceados.
2. **Regla de faltas:** asigna la clase cuyo promedio de faltas está más cerca del alumno. Es lo que haría una persona con sentido común.

Resultados en el **conjunto de prueba** (445 alumnos que el modelo nunca vio):

| Modelo | Exactitud | F1 macro | Recall F |
|---|---|---|---|
| Base: clase más común | 0.535 | 0.139 | 1.000 |
| Base: regla de faltas | 0.636 | 0.470 | 0.794 |
| **Regresión logística (elegido)** | **0.798** | **0.683** | **0.878** |
| Árbol de decisión | 0.694 | 0.553 | 0.815 |
| Bosque aleatorio | 0.766 | 0.619 | 0.899 |

El modelo elegido supera a la mejor línea base por **+0.21 de F1 macro**. La línea base 1 tiene recall F = 1.0 solo porque dice F a todos, así que no sirve como alerta.

## 6. Casos representativos

| Caso | Esperado | Resultado |
|---|---|---|
| Alumno constante (18 h de estudio, 1 falta, tutoría, apoyo alto) | A | A (p = 0.99) |
| Alumno en riesgo (2 h, 25 faltas, sin apoyo) | F | F + alerta |
| Alumno intermedio (valores promedio) | C o D | D (p = 0.72) |
| **Límite:** valores extremos (0 h de estudio, 29 faltas) | F | F + alerta |
| **Límite:** señales contradictorias (20 h de estudio, 22 faltas) | dudoso | D (p = 0.71) |
| **Inválido:** edad 30 y horas negativas | rechazo | Rechazado con mensaje claro |

`pruebas.py` además verifica: archivo inexistente o con columnas faltantes, fronteras del GPA, limpieza de etiquetas, que no haya fuga de información, que entrenamiento y prueba no se mezclen, entradas con texto o decimales donde van enteros, que el modelo supere a las líneas base, que las probabilidades sumen 1, que **más faltas nunca mejoren la clase** y que dos ejecuciones den el mismo resultado.

## 7. Análisis de errores y limitaciones

**Errores.** En la matriz de confusión, 89 de los 90 errores caen en una **clase vecina** (B↔C, D↔F, etc.); el modelo nunca confunde A con F. El error más importante son los **29 alumnos F predichos como D**: son alumnos en riesgo que no reciben alerta.

**Limitaciones.**

- **Datos sintéticos:** los resultados no garantizan el mismo desempeño con alumnos reales. Habría que reentrenar con datos de la escuela.
- **Variabilidad:** al repetir la división con 20 semillas distintas, el F1 macro va de 0.65 a 0.76 y el recall F de 0.85 a 0.92. La meta se cumple en promedio, pero queda justa en algunas divisiones.
- **Pocas faltas explican casi todo:** la regla de faltas sola ya logra 64 % de exactitud. Faltan factores como salud, trabajo o situación económica.
- Las clases A y B tienen pocos ejemplos (71 y 229), por lo que se predicen peor.
- Se descartaron 168 filas; si el error estaba en el GPA y no en la clase, se perdió información.
- Predice la calificación **del año**: para que la alerta sea temprana, faltas y horas de estudio deberían medirse a mitad del ciclo.

## 8. Ética, sesgos y mitigación

**Auditoría de sesgos.** Se comparó la exactitud por grupo en el conjunto de prueba (género: 0 = masculino, 1 = femenino; etnia: 0 = caucásico, 1 = afroamericano, 2 = asiático, 3 = otro):

- Género: 0.81 vs 0.79 (brecha 0.02).
- Etnia: entre 0.73 (grupos 1 y 2) y 0.87 (grupo 3) (brecha 0.13).

Los grupos son chicos (52 a 229 alumnos), así que la brecha cambia según la división: con 20 semillas, la de etnia varió entre 0.02 y 0.23. Con validación cruzada sobre los 2,224 alumnos, el **grupo 1 sale de forma consistente como el de menor exactitud** (0.75 contra 0.80–0.81 del resto).

| Riesgo | Mitigación |
|---|---|
| Discriminar por género o etnia | No se usan como entradas; solo para auditar. Revisar la brecha cada vez que se reentrene. |
| Etiquetar o estigmatizar al alumno | La predicción la ve solo el tutor; una F se traduce en **más apoyo**, nunca en sanciones. |
| Decidir calificaciones, becas o bajas con el modelo | Es una herramienta de **apoyo para priorizar tutorías**; la decisión final siempre es humana. |
| Alumnos en riesgo sin alerta (falsos negativos) | Se prioriza el recall de F (meta ≥ 0.85) y se usa `class_weight="balanced"`. El tutor debe seguir revisando a todos. |
| Privacidad con datos reales | Si se usara con alumnos reales (menores de edad): consentimiento de padres, datos anonimizados y cumplimiento de la ley de protección de datos personales. |
| Entradas erróneas | `validar_alumno` rechaza valores fuera de rango, texto o decimales en variables enteras. |

## Crédito del dataset

Rabie El Kharoua, *Students Performance Dataset*, Kaggle, 2024. Licencia CC BY 4.0.
