# programa principal: entrena, evalua y guarda todo en la carpeta resultados/
# uso: python entrenar.py
#
# pasos: 1) cargar y limpiar  2) dividir entrenamiento/prueba
#        3) elegir modelo con validacion cruzada (solo entrenamiento)
#        4) evaluar UNA vez en prueba contra las lineas base
#        5) auditar sesgos  6) correr casos representativos  7) guardar resultados

import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")  # guarda las graficas sin abrir ventanas
import matplotlib.pyplot as plt

import config
from datos import ErrorDatos, cargar_datos, dividir, limpiar_datos, validar_alumno
from modelo import (auditoria_sesgos, evaluar, lineas_base, matriz_confusion,
                    modelos_candidatos, predecir_alumno, validacion_cruzada)

RAIZ = os.path.dirname(os.path.abspath(__file__))


def correr_casos(modelo):
    salida = []
    for caso in config.CASOS:
        try:
            resultado = predecir_alumno(modelo, validar_alumno(caso["datos"]))
            texto = f"clase {resultado['clase']} (p={resultado['probabilidades'][resultado['clase']]:.2f})"
            if resultado["en_riesgo"]:
                texto += " ALERTA"
        except ErrorDatos as error:
            texto = "RECHAZADO: " + str(error)
        salida.append({"caso": caso["nombre"], "esperado": caso["esperado"], "resultado": texto})
    return salida


def guardar_graficas(resultados_prueba, matriz, nombre_modelo, carpeta):
    # 1) comparacion de F1 macro: lineas base (gris) contra modelos (azul)
    nombres = list(resultados_prueba.keys())
    valores = [resultados_prueba[n]["f1_macro"] for n in nombres]
    colores = ["gray" if n.startswith("base") else "tab:blue" for n in nombres]
    figura, eje = plt.subplots(figsize=(7, 3.5))
    eje.barh(nombres, valores, color=colores)
    for i, valor in enumerate(valores):
        eje.text(valor + 0.01, i, f"{valor:.2f}", va="center")
    eje.set_xlim(0, 1)
    eje.invert_yaxis()
    eje.set_xlabel("F1 macro en el conjunto de prueba")
    eje.set_title("Lineas base (gris) contra modelos de IA (azul)")
    figura.tight_layout()
    figura.savefig(os.path.join(carpeta, "comparacion_modelos.png"), dpi=120)
    plt.close(figura)

    # 2) matriz de confusion del modelo elegido
    etiquetas = list(config.NOMBRES_CLASE.values())
    figura, eje = plt.subplots(figsize=(5, 4.5))
    eje.imshow(matriz, cmap="Blues")
    for i in range(5):
        for j in range(5):
            color = "white" if matriz[i][j] > matriz.max() / 2 else "black"
            eje.text(j, i, matriz[i][j], ha="center", va="center", color=color)
    eje.set_xticks(range(5), etiquetas)
    eje.set_yticks(range(5), etiquetas)
    eje.set_xlabel("Clase predicha")
    eje.set_ylabel("Clase real")
    eje.set_title("Matriz de confusion - " + nombre_modelo)
    figura.tight_layout()
    figura.savefig(os.path.join(carpeta, "matriz_confusion.png"), dpi=120)
    plt.close(figura)


def ejecutar(carpeta_resultados, mostrar=True):
    lineas = []  # lo que se imprime tambien se guarda en resumen.txt como evidencia

    def escribir(texto=""):
        lineas.append(texto)
        if mostrar:
            print(texto)

    # 1) datos
    datos, reporte = limpiar_datos(cargar_datos(os.path.join(RAIZ, config.ARCHIVO_DATOS)))
    X_ent, X_prueba, y_ent, y_prueba = dividir(datos)
    escribir("1. DATOS")
    escribir(f"   filas originales: {reporte['filas_originales']}  |  "
             f"etiquetas inconsistentes descartadas: {reporte['etiquetas_inconsistentes']}  |  "
             f"filas finales: {reporte['filas_finales']}")
    escribir(f"   alumnos por clase: {reporte['alumnos_por_clase']}")
    escribir(f"   entrenamiento: {len(X_ent)}  |  prueba: {len(X_prueba)}")

    # 2) seleccion del modelo con validacion cruzada (la prueba no se toca)
    cv = validacion_cruzada(X_ent, y_ent)
    mejor = max(cv, key=lambda nombre: cv[nombre][0])
    escribir("\n2. VALIDACION CRUZADA (5 pliegues, solo entrenamiento) - F1 macro")
    for nombre, (promedio, desviacion) in cv.items():
        escribir(f"   {nombre:<22} {promedio:.3f} +/- {desviacion:.3f}")
    escribir(f"   modelo elegido: {mejor}")

    # 3) entrenar todo con el conjunto de entrenamiento y evaluar UNA vez en prueba
    todos = {**lineas_base(), **modelos_candidatos()}
    resultados_prueba = {}
    predicciones = {}
    for nombre, modelo in todos.items():
        modelo.fit(X_ent, y_ent)
        predicciones[nombre] = modelo.predict(X_prueba)
        resultados_prueba[nombre] = evaluar(y_prueba, predicciones[nombre])
    modelo_final = todos[mejor]

    escribir("\n3. CONJUNTO DE PRUEBA (datos nunca vistos)")
    escribir(f"   {'modelo':<22}{'exactitud':>10}{'f1_macro':>10}{'recall_F':>10}")
    for nombre, m in resultados_prueba.items():
        marca = "  <- elegido" if nombre == mejor else ""
        escribir(f"   {nombre:<22}{m['exactitud']:>10.3f}{m['f1_macro']:>10.3f}"
                 f"{m['recall_F']:>10.3f}{marca}")

    m = resultados_prueba[mejor]
    cumple = m["f1_macro"] >= config.META_F1_MACRO and m["recall_F"] >= config.META_RECALL_F
    escribir(f"\n   Objetivo: f1_macro >= {config.META_F1_MACRO} y recall_F >= "
             f"{config.META_RECALL_F}  ->  {'CUMPLE' if cumple else 'NO CUMPLE'}")

    # 4) auditoria de sesgos
    datos_prueba = datos.loc[X_prueba.index]
    sesgos = auditoria_sesgos(datos_prueba, y_prueba, predicciones[mejor],
                              config.VARIABLES_SENSIBLES)
    escribir("\n4. AUDITORIA DE SESGOS (exactitud por grupo)")
    for variable, info in sesgos.items():
        grupos = ", ".join(f"{g}: {d['exactitud']:.2f} (n={d['alumnos']})"
                           for g, d in info["grupos"].items())
        escribir(f"   {variable:<10} {grupos}  |  brecha {info['brecha']:.2f}")

    # 5) casos representativos
    casos = correr_casos(modelo_final)
    escribir("\n5. CASOS REPRESENTATIVOS")
    for caso in casos:
        escribir(f"   {caso['caso']:<38} esperado {caso['esperado']:<8} -> {caso['resultado']}")

    # 6) guardar resultados
    os.makedirs(carpeta_resultados, exist_ok=True)
    matriz = matriz_confusion(y_prueba, predicciones[mejor])
    joblib.dump(modelo_final, os.path.join(carpeta_resultados, "modelo.joblib"))
    guardar_graficas(resultados_prueba, matriz, mejor, carpeta_resultados)
    metricas = {
        "calidad_datos": reporte, "validacion_cruzada": cv, "modelo_elegido": mejor,
        "prueba": resultados_prueba, "matriz_confusion": matriz.tolist(),
        "cumple_objetivo": bool(cumple), "auditoria_sesgos": sesgos,
        "casos_representativos": casos,
    }
    with open(os.path.join(carpeta_resultados, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    with open(os.path.join(carpeta_resultados, "resumen.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    escribir("\nResultados guardados en la carpeta resultados/")
    return metricas


if __name__ == "__main__":
    try:
        ejecutar(os.path.join(RAIZ, config.CARPETA_RESULTADOS))
    except ErrorDatos as error:
        print("ERROR en los datos: " + str(error))
        sys.exit(2)
