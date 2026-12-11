"""Metadata features for notebook 10: log total cost, log EU contribution, duration in
days, number of participating countries, and coordinator country. Do not use IDs,
labels, EuroSciVoc codes, publication or patent IDs, calls or topics as predictors.
Return an unfitted preprocessor so it can be fitted on training data only."""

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
    """Count unique country codes in countryContr (for example, 'BE|318125.0 DE|175000.0' gives 2). Return NaN for missing input."""
    if not isinstance(texto, str) or not texto.strip():
        return np.nan
    return len(set(x.split('|')[0].strip() for x in texto.split()))


def pais_coordinador(texto):
    """Deduplicate repeated coordinator codes while preserving distinct codes listed together.
The audit found nine rows with a repeated code, separated by a semicolon."""
    if not isinstance(texto, str) or not texto.strip():
        return 'desconocido'
    codigos = sorted(set(c.strip() for c in texto.split(';') if c.strip()))
    return ';'.join(codigos) if codigos else 'desconocido'


def comprobar_metadatos(data):
    """Count quality issues in raw metadata without changing the input rows."""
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
    """Build the five predictors, aligned to the input index. Treat invalid amounts, zero total
cost, missing or inverted dates, and missing participant countries as missing where relevant.
Numeric imputation uses the training median and a missingness indicator."""
    coste = data['totalCost'].where(data['totalCost'] > 0)                  # zero or negative -> NaN
    contribucion = data['ecMaxContribution'].where(data['ecMaxContribution'] >= 0)
    duracion = (data['endDate'] - data['startDate']).dt.days
    duracion = duracion.where(duracion >= 0)                                # inverted dates -> NaN
    X = pd.DataFrame({
        'log_coste_total': np.log1p(coste),        # log transform for skewed amounts
        'log_contribucion_ue': np.log1p(contribucion),
        'duracion_dias': duracion.astype(float),
        'n_paises': data['countryContr'].map(numero_paises).astype(float),
        'pais_coordinador': data['coordinatorCountry'].map(pais_coordinador),
    }, index=data.index)
    assert not set(X.columns) & set(PROHIBIDAS), 'A prohibited field appears among the predictors'
    return X


def crear_preprocesador():
    """Return an unfitted preprocessing pipeline. Impute numeric values with the training
median and a missingness indicator, then scale. One-hot encode coordinator country with a
minimum training frequency of 10. Use sparse output for concatenation with TF-IDF."""
    numerico = Pipeline([('imputar', SimpleImputer(strategy='median', add_indicator=True)),
                         ('escalar', StandardScaler())])
    categorico = OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=10)
    return ColumnTransformer([('num', numerico, NUMERICAS), ('cat', categorico, CATEGORICAS)],
                             sparse_threshold=1.0)   # keep the combined result sparse
