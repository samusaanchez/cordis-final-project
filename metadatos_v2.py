"""
metadatos_v2.py - Variables de metadatos para la extensión "¿Qué aporta el texto?".

Construye, en un único sitio, las variables que usan el notebook 10 y la evaluación final:
    - log_coste_total      = log(1 + totalCost)
    - log_contribucion_ue  = log(1 + ecMaxContribution)
    - duracion_dias        = endDate - startDate, en días
    - n_paises             = número de países participantes (entradas únicas de countryContr)
    - pais_coordinador     = coordinatorCountry (categórica)

NO se usan como predictores: projectID, etiquetas, códigos EuroSciVoc, publicaciones,
patentes, ni identificadores de convocatoria o tema (fundingScheme, topic, masterCall,
subCall), porque describen el programa temático y serían casi la propia etiqueta.

El preprocesado (imputación, estandarización, one-hot) se devuelve SIN ajustar: el
notebook lo ajusta solo con train.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERICAS = ['log_coste_total', 'log_contribucion_ue', 'duracion_dias', 'n_paises']
CATEGORICAS = ['pais_coordinador']
PREDICTORES = NUMERICAS + CATEGORICAS
PROHIBIDAS = ['projectID', 'label1', 'label2', 'euroSciVocCode', 'codigos',
              'publicationID', 'patentID', 'fundingScheme', 'topic', 'topic_title',
              'masterCall', 'subCall', 'rcn']


def numero_paises(texto):
    """Número de países en countryContr ('BE|318125.0 DE|175000.0' -> 2). NaN si no hay dato."""
    if not isinstance(texto, str) or not texto.strip():
        return np.nan
    return len(set(x.split('|')[0].strip() for x in texto.split()))


def pais_coordinador(texto):
    """Normaliza códigos repetidos idénticos; preserva conjuntos distintos explícitos.

    La auditoría encontró nueve registros de un único país repetido con ';'.
    No se elige arbitrariamente un país si hay varios distintos.
    """
    if not isinstance(texto, str) or not texto.strip():
        return 'desconocido'
    codigos = sorted(set(c.strip() for c in texto.split(';') if c.strip()))
    return ';'.join(codigos) if codigos else 'desconocido'


def comprobar_metadatos(data):
    """Recuentos de calidad de los metadatos en bruto. No modifica nada.

    Comprueba importes negativos, fechas invertidas
    y los casos que se tratan como valor ausente en construir_metadatos.
    """
    duracion = (data['endDate'] - data['startDate']).dt.days
    formato_ok = data['countryContr'].map(
        lambda t: isinstance(t, str) and all('|' in x for x in t.split()))
    return pd.Series({
        'totalCost negativo': int((data['totalCost'] < 0).sum()),
        'ecMaxContribution negativa': int((data['ecMaxContribution'] < 0).sum()),
        'totalCost igual a 0': int((data['totalCost'] == 0).sum()),
        'totalCost ausente': int(data['totalCost'].isna().sum()),
        'ecMaxContribution ausente': int(data['ecMaxContribution'].isna().sum()),
        'fechas ausentes (inicio o fin)': int(duracion.isna().sum()),
        'fechas invertidas (fin < inicio)': int((duracion < 0).sum()),
        'countryContr con formato inesperado': int((~formato_ok).sum()),
        'coordinatorCountry ausente': int(data['coordinatorCountry'].isna().sum()),
    })


def construir_metadatos(data):
    """DataFrame con las 5 variables predictoras, alineado con data (mismo índice).

    Tratamiento de valores problemáticos (todos pasan a ausentes y se imputan después,
    con la mediana de train, añadiendo una columna indicadora):
    - importes negativos -> ausentes (no tienen sentido como coste o contribución);
    - totalCost == 0 -> ausente: en esos proyectos la contribución UE es mayor que el
      coste, lo que indica un coste no informado, no un coste real de 0;
    - fechas ausentes o invertidas (fin < inicio) -> duración ausente;
    - countryContr ausente o vacío -> número de países ausente.
    """
    coste = data['totalCost'].where(data['totalCost'] > 0)                  # 0 o negativo -> NaN
    contribucion = data['ecMaxContribution'].where(data['ecMaxContribution'] >= 0)
    duracion = (data['endDate'] - data['startDate']).dt.days
    duracion = duracion.where(duracion >= 0)                                # invertidas -> NaN
    X = pd.DataFrame({
        'log_coste_total': np.log1p(coste),        # log: los importes están muy sesgados
        'log_contribucion_ue': np.log1p(contribucion),
        'duracion_dias': duracion.astype(float),
        'n_paises': data['countryContr'].map(numero_paises).astype(float),
        'pais_coordinador': data['coordinatorCountry'].map(pais_coordinador),
    }, index=data.index)
    assert not set(X.columns) & set(PROHIBIDAS), 'Una variable prohibida se ha colado como predictor'
    return X


def crear_preprocesador():
    """Preprocesado SIN ajustar (se ajusta solo con train en el notebook).

    - Numéricas: imputación por la mediana + indicador de valor ausente, y estandarización.
    - País coordinador: one-hot; los países con menos de 10 proyectos EN TRAIN se agrupan
      en una categoría "poco frecuente", y un país no visto en train se trata igual.
    Salida dispersa, para poder concatenarla con el TF-IDF.
    """
    numerico = Pipeline([('imputar', SimpleImputer(strategy='median', add_indicator=True)),
                         ('escalar', StandardScaler())])
    categorico = OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=10)
    return ColumnTransformer([('num', numerico, NUMERICAS), ('cat', categorico, CATEGORICAS)],
                             sparse_threshold=1.0)   # devuelve siempre matriz dispersa
