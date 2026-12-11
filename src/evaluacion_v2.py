"""Fixed-class metrics, prediction checks and uncertainty for notebook 07.

Every resample averages the same class list, assigning zero to an absent class with
no predictions. Return the sampled indices for reproducibility. Compare models using
the interval of each paired difference, not overlap of separate intervals. Validate
the prediction files before scoring the test split."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, classification_report


def f1_macro(y, pred, clases):
    """Macro-F1 over a fixed class list; a class with no examples or predictions scores zero."""
    return f1_score(y, pred, labels=clases, average='macro', zero_division=0)


def metricas(y, pred, clases):
    return {'accuracy': accuracy_score(y, pred), 'f1_macro': f1_macro(y, pred, clases)}


def comprobar_predicciones(tabla, nombre, ids_esperados, clases):
    """Fail before scoring test if a prediction file has the wrong columns, IDs, split or labels.

ids_esperados maps each split to the expected set of project IDs from the fixed partition.
clases is the set of labels valid for this model."""
    assert list(tabla.columns) == ['projectID', 'conjunto', 'pred'], f'{nombre}: unexpected columns {list(tabla.columns)}'
    assert not tabla['projectID'].duplicated().any(), f'{nombre}: duplicate projectID values'
    assert not tabla.isna().any().any(), f'{nombre}: missing values (NaN)'
    for conj, ids in ids_esperados.items():
        en_fichero = set(tabla.loc[tabla['conjunto'] == conj, 'projectID'])
        assert en_fichero == ids, f'{nombre}: projectID values for {conj} do not match the split'
    assert set(tabla['conjunto']) == set(ids_esperados), f'{nombre}: unexpected splits {set(tabla["conjunto"])}'
    invalidas = set(tabla['pred']) - set(clases)
    assert not invalidas, f'{nombre}: invalid labels {sorted(invalidas)[:5]}'


def bootstrap_emparejado(y, predicciones, clases, B=1000, seed=42):
    """Evaluate all models on the same B test resamples. Return macro-F1 and accuracy tables
and the B-by-n matrix of sampled indices."""
    rng = np.random.default_rng(seed)
    n = len(y)
    indices = rng.integers(0, n, size=(B, n))   # each row samples n positions with replacement
    f1s = {m: np.empty(B) for m in predicciones}
    accs = {m: np.empty(B) for m in predicciones}
    for b in range(B):
        idx = indices[b]
        for m, pred in predicciones.items():
            f1s[m][b] = f1_macro(y[idx], pred[idx], clases)
            accs[m][b] = np.mean(y[idx] == pred[idx])
    return pd.DataFrame(f1s), pd.DataFrame(accs), indices


def intervalo(valores, nivel=0.95):
    """Percentile bootstrap interval (2.5th and 97.5th percentiles for 95%)."""
    cola = 100 * (1 - nivel) / 2
    return float(np.percentile(valores, cola)), float(np.percentile(valores, 100 - cola))


def diferencias_emparejadas(remuestreos, pares, valor_observado):
    """Return the observed A minus B and its paired 95% interval for each requested pair.
An interval that includes zero does not establish a difference on this split."""
    filas = []
    for a, b in pares:
        dif = remuestreos[a] - remuestreos[b]   # use the same resample for both models
        bajo, alto = intervalo(dif)
        filas.append({'A': a, 'B': b, 'diferencia_A_menos_B': valor_observado[a] - valor_observado[b],
                      'IC95_bajo': bajo, 'IC95_alto': alto,
                      'IC_excluye_0': not (bajo <= 0 <= alto)})
    return pd.DataFrame(filas)


def tabla_por_clase(y, pred, clases):
    """Precision, recall, F1 and support for each label in the fixed class list."""
    informe = classification_report(y, pred, labels=clases, output_dict=True, zero_division=0)
    tabla = pd.DataFrame({c: informe[c] for c in clases}).T
    tabla['support'] = tabla['support'].astype(int)
    return tabla.sort_values('support', ascending=False)


def guardar_predicciones(ruta_csv, data, predicciones):
    """Save model predictions in the shared format: projectID, conjunto and pred.
Each val/test prediction array follows the corresponding order in data. Test labels
are not read here."""
    filas = []
    for conj, pred in predicciones.items():
        ids = data.loc[data['conjunto'] == conj, 'projectID'].to_numpy()
        assert len(ids) == len(pred), f'{conj}: {len(ids)} projects but {len(pred)} predictions'
        filas.append(pd.DataFrame({'projectID': ids, 'conjunto': conj, 'pred': pred}))
    pd.concat(filas, ignore_index=True).to_csv(ruta_csv, index=False)
