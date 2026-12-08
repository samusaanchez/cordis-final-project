"""
evaluacion_v2.py - Métricas, comprobaciones e incertidumbre para la evaluación final (07 v3).

Versión 2 de evaluacion.py (que no se modifica). Cambios:
- El F1 macro se calcula SIEMPRE sobre la lista fija de clases (las 39 de train en nivel 2,
  las 6 en nivel 1), con zero_division=0. Así cada remuestreo bootstrap promedia las mismas
  clases aunque alguna clase rara no aparezca en él (su F1 cuenta como 0 en ese remuestreo).
- El bootstrap devuelve también los índices remuestreados, para guardarlos (trazabilidad).
- Las diferencias se piden por pares explícitos y se interpretan SOLO por el intervalo
  del 95 % de la diferencia emparejada (no por el solapamiento de intervalos marginales).
- Funciones de comprobación de ficheros de predicciones, para abortar antes de mirar el test.

El bootstrap no aparece en las diapositivas del curso: es estadística estándar
(Efron y Tibshirani, 1993) y se cita como material externo en el README.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, classification_report


def f1_macro(y, pred, clases):
    """F1 macro sobre una lista FIJA de clases; una clase sin ejemplos ni predicciones cuenta 0."""
    return f1_score(y, pred, labels=clases, average='macro', zero_division=0)


def metricas(y, pred, clases):
    return {'accuracy': accuracy_score(y, pred), 'f1_macro': f1_macro(y, pred, clases)}


def comprobar_predicciones(tabla, nombre, ids_esperados, clases):
    """Aborta (assert) si un fichero de predicciones no es válido. Se llama ANTES de cualquier métrica de test.

    tabla: DataFrame con columnas projectID, conjunto, pred.
    ids_esperados: {'val': set de projectID, 'test': set de projectID} según la partición fija.
    clases: clases válidas para ese modelo.
    """
    assert list(tabla.columns) == ['projectID', 'conjunto', 'pred'], f'{nombre}: columnas inesperadas {list(tabla.columns)}'
    assert not tabla['projectID'].duplicated().any(), f'{nombre}: projectID duplicados'
    assert not tabla.isna().any().any(), f'{nombre}: hay valores vacíos (NaN)'
    for conj, ids in ids_esperados.items():
        en_fichero = set(tabla.loc[tabla['conjunto'] == conj, 'projectID'])
        assert en_fichero == ids, f'{nombre}: los projectID de {conj} no coinciden con la partición'
    assert set(tabla['conjunto']) == set(ids_esperados), f'{nombre}: conjuntos inesperados {set(tabla["conjunto"])}'
    invalidas = set(tabla['pred']) - set(clases)
    assert not invalidas, f'{nombre}: clases no válidas {sorted(invalidas)[:5]}'


def bootstrap_emparejado(y, predicciones, clases, B=1000, seed=42):
    """F1 macro y accuracy de cada modelo en B remuestreos del test, LOS MISMOS para todos los modelos.

    Devuelve (f1s, accs, indices): dos DataFrames (B filas x modelos) y la matriz de índices
    remuestreados (B x n), que se guarda para poder reproducir cada remuestreo.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    indices = rng.integers(0, n, size=(B, n))   # cada fila: n posiciones al azar con reemplazo
    f1s = {m: np.empty(B) for m in predicciones}
    accs = {m: np.empty(B) for m in predicciones}
    for b in range(B):
        idx = indices[b]
        for m, pred in predicciones.items():
            f1s[m][b] = f1_macro(y[idx], pred[idx], clases)
            accs[m][b] = np.mean(y[idx] == pred[idx])
    return pd.DataFrame(f1s), pd.DataFrame(accs), indices


def intervalo(valores, nivel=0.95):
    """Intervalo bootstrap por percentiles (2,5 y 97,5 para el 95 %)."""
    cola = 100 * (1 - nivel) / 2
    return float(np.percentile(valores, cola)), float(np.percentile(valores, 100 - cola))


def diferencias_emparejadas(remuestreos, pares, valor_observado):
    """Diferencia A - B para cada par, con el intervalo del 95 % de la diferencia emparejada.

    pares: lista de (A, B). valor_observado: {modelo: métrica en el test completo}.
    Interpretación: solo si el intervalo de la DIFERENCIA no contiene 0 se puede decir que,
    con este test, A y B difieren. No se interpreta el solapamiento de intervalos marginales.
    """
    filas = []
    for a, b in pares:
        dif = remuestreos[a] - remuestreos[b]   # mismo remuestreo para los dos modelos
        bajo, alto = intervalo(dif)
        filas.append({'A': a, 'B': b, 'diferencia_A_menos_B': valor_observado[a] - valor_observado[b],
                      'IC95_bajo': bajo, 'IC95_alto': alto,
                      'IC_excluye_0': not (bajo <= 0 <= alto)})
    return pd.DataFrame(filas)


def tabla_por_clase(y, pred, clases):
    """Precisión, recall, F1 y support de cada clase de la lista fija."""
    informe = classification_report(y, pred, labels=clases, output_dict=True, zero_division=0)
    tabla = pd.DataFrame({c: informe[c] for c in clases}).T
    tabla['support'] = tabla['support'].astype(int)
    return tabla.sort_values('support', ascending=False)


def guardar_predicciones(ruta_csv, data, predicciones):
    """Guarda projectID, conjunto y predicción de un modelo (formato común a todos los modelos).

    predicciones: {'val': array, 'test': array}, cada array en el orden de data para ese conjunto.
    Solo se guardan predicciones: aquí no se lee ninguna etiqueta del test.
    """
    filas = []
    for conj, pred in predicciones.items():
        ids = data.loc[data['conjunto'] == conj, 'projectID'].to_numpy()
        assert len(ids) == len(pred), f'{conj}: {len(ids)} proyectos pero {len(pred)} predicciones'
        filas.append(pd.DataFrame({'projectID': ids, 'conjunto': conj, 'pred': pred}))
    pd.concat(filas, ignore_index=True).to_csv(ruta_csv, index=False)
