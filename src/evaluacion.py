"""Shared metrics for the CORDIS final evaluation.

Functions take saved predictions and true labels without fitting a model. The paired
bootstrap samples test projects with replacement, using the same indices for each model.
The 95% percentile interval uses the 2.5th and 97.5th percentiles."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, classification_report


def metricas(y, pred):
    """Accuracy and macro-F1, the unweighted mean of class F1 scores."""
    return {'accuracy': accuracy_score(y, pred),
            'f1_macro': f1_score(y, pred, average='macro', zero_division=0)}


def bootstrap_emparejado(y, predicciones, B=1000, seed=42):
    """Return one row of macro-F1 and accuracy per resample, with one column per model.

A class absent from both true and predicted labels in a resample is excluded by this
legacy implementation. Use evaluacion_v2 when every fixed label must count."""
    rng = np.random.default_rng(seed)  # fixed seed for reproducible intervals
    n = len(y)
    f1s = {m: [] for m in predicciones}
    accs = {m: [] for m in predicciones}
    for _ in range(B):
        idx = rng.integers(0, n, n)  # sample n positions with replacement
        for m, pred in predicciones.items():
            f1s[m].append(f1_score(y[idx], pred[idx], average='macro', zero_division=0))
            accs[m].append(np.mean(y[idx] == pred[idx]))
    return pd.DataFrame(f1s), pd.DataFrame(accs)


def intervalo(valores, nivel=0.95):
    """Percentile bootstrap interval, with equal probability in the two tails."""
    cola = 100 * (1 - nivel) / 2
    return np.percentile(valores, cola), np.percentile(valores, 100 - cola)


def tabla_diferencias(remuestreos, referencia):
    """Compare each model with the reference on the same resamples. An interval that includes
zero does not distinguish the models on this test split."""
    filas = []
    for m in remuestreos.columns:
        if m == referencia:
            continue
        dif = remuestreos[m] - remuestreos[referencia]  # compare models on the same resample
        bajo, alto = intervalo(dif)
        filas.append({'modelo': m, 'diferencia_media': dif.mean(),
                      'IC95_bajo': bajo, 'IC95_alto': alto,
                      'significativa': not (bajo <= 0 <= alto)})
    return pd.DataFrame(filas)


def tabla_por_clase(y, pred):
    """Precision, recall, F1 and support for each class."""
    informe = classification_report(y, pred, output_dict=True, zero_division=0)
    tabla = pd.DataFrame(informe).T
    # Remove aggregate rows to keep only per-class metrics.
    tabla = tabla.drop(index=['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
    tabla['support'] = tabla['support'].astype(int)
    return tabla.sort_values('support', ascending=False)
