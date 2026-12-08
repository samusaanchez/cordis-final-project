"""
evaluacion.py - Métricas e incertidumbre para la evaluación final del proyecto CORDIS.

Funciones compartidas por el notebook de evaluación final (07). Todo se calcula a partir de
etiquetas verdaderas y predichas: ninguna función entrena ni ajusta nada.

Incertidumbre (enunciado §4.4): bootstrap del conjunto de test. Se remuestrean los proyectos
de test con reemplazo B veces y se recalcula la métrica en cada remuestreo. El intervalo del
95 % son los percentiles 2,5 y 97,5 de esas B cifras. Para comparar modelos se usan los MISMOS
remuestreos para todos (bootstrap emparejado): así la diferencia entre dos modelos se mide
sobre exactamente los mismos proyectos en cada repetición.
Nota: el bootstrap no aparece en las diapositivas del curso; es estadística estándar y se
indica como material externo en el README.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, classification_report


def metricas(y, pred):
    """Accuracy y F1 macro (media sin ponderar del F1 de cada clase)."""
    return {'accuracy': accuracy_score(y, pred),
            'f1_macro': f1_score(y, pred, average='macro', zero_division=0)}


def bootstrap_emparejado(y, predicciones, B=1000, seed=42):
    """F1 macro y accuracy de cada modelo en B remuestreos del test (los mismos para todos).

    y: etiquetas verdaderas del test (array).
    predicciones: diccionario {nombre del modelo: array de predicciones sobre el test}.
    Devuelve dos DataFrames (f1_macro y accuracy) con una fila por remuestreo y una
    columna por modelo.

    Detalle: si una clase muy pequeña no aparece en un remuestreo ni en sus predicciones,
    f1_score la ignora en ese remuestreo (solo promedia las clases presentes). Es la
    convención de scikit-learn y se aplica igual a todos los modelos.
    """
    rng = np.random.default_rng(seed)  # semilla fija: los intervalos son reproducibles
    n = len(y)
    f1s = {m: [] for m in predicciones}
    accs = {m: [] for m in predicciones}
    for _ in range(B):
        idx = rng.integers(0, n, n)  # n posiciones al azar CON reemplazo
        for m, pred in predicciones.items():
            f1s[m].append(f1_score(y[idx], pred[idx], average='macro', zero_division=0))
            accs[m].append(np.mean(y[idx] == pred[idx]))
    return pd.DataFrame(f1s), pd.DataFrame(accs)


def intervalo(valores, nivel=0.95):
    """Percentiles que dejan fuera (1 - nivel) / 2 por cada lado: intervalo bootstrap."""
    cola = 100 * (1 - nivel) / 2
    return np.percentile(valores, cola), np.percentile(valores, 100 - cola)


def tabla_diferencias(remuestreos, referencia):
    """Diferencia de cada modelo con el de referencia, con su intervalo del 95 %.

    Una diferencia solo se interpreta si su intervalo NO contiene el 0: si lo contiene,
    con este test no se puede distinguir de ruido de muestreo.
    """
    filas = []
    for m in remuestreos.columns:
        if m == referencia:
            continue
        dif = remuestreos[m] - remuestreos[referencia]  # mismo remuestreo -> diferencia emparejada
        bajo, alto = intervalo(dif)
        filas.append({'modelo': m, 'diferencia_media': dif.mean(),
                      'IC95_bajo': bajo, 'IC95_alto': alto,
                      'significativa': not (bajo <= 0 <= alto)})
    return pd.DataFrame(filas)


def tabla_por_clase(y, pred):
    """Precisión, recall, F1 y número de ejemplos (support) de cada clase."""
    informe = classification_report(y, pred, output_dict=True, zero_division=0)
    tabla = pd.DataFrame(informe).T
    # Quitamos las filas de resumen para quedarnos solo con las clases.
    tabla = tabla.drop(index=['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
    tabla['support'] = tabla['support'].astype(int)
    return tabla.sort_values('support', ascending=False)
