"""
datos_v3.py - Data loading, labeling, split, preprocessing and Block 4 utilities.

Version 3: contains UNCHANGED all the functions of datos_v2.py (which in turn contains
unchanged those of datos.py) and adds:
- cargar_conjunto_trabajo: data + saved split + saved lemmas in a single step;
- todas_las_label2: all the level-2 categories of a project (for error analysis);
- vector_medio: Word2Vec representation of a document as the mean of its words.
Created as a new file so the earlier versions, used by 01, 02 and 03, stay untouched.

Module shared by all the notebooks of the project. The labeling rule
(brief, section 3) is written only here, so that every experiment
uses exactly the same label and no copies can diverge.

The Excel files are NOT part of the repository (brief, section 6):
they are always read from a local folder passed as an argument.

Typical use in a notebook:
    import datos_v3 as datos
    data, projects, scivoc = datos.cargar_conjunto_trabajo(DATA_DIR)
"""

import json          # turns the '[155, 137, ...]' text of euroSciVocCode into a list
import numpy as np   # Word2Vec vectors
import pandas as pd  # reading the Excel files and handling tables
from sklearn.model_selection import train_test_split  # stratified split (the same function as the labs)


def cargar_datos(data_dir):
    """Reads projects.xlsx and SciVocCodes.xlsx from the data_dir folder, without modifying them.

    Returns two DataFrames: projects (one row per H2020 project) and
    scivoc (one row per EuroSciVoc vocabulary term).
    """
    projects = pd.read_excel(f'{data_dir}/projects.xlsx')
    scivoc = pd.read_excel(f'{data_dir}/SciVocCodes.xlsx')
    return projects, scivoc


def construir_diccionario(scivoc):
    """Dictionary EuroSciVoc code -> list of names of its path, from the root down.

    Example: 1373 -> ['social sciences', 'sociology'].
    - Only the rows with 'code' are used: the 3 rows without a code cannot be
      cited by any project (checked in 01_datos_etiquetas).
    - We use the names from full_path, not the numbers from full_code, because they are
      readable in tables and plots; in the rows with a code both paths have
      the same depth, so the level obtained is the same.
    """
    con_codigo = scivoc.dropna(subset=['code'])
    codigo_a_ruta = {}
    for code, path in zip(con_codigo['code'], con_codigo['full_path']):
        nombres = path.strip('/').split('/')  # '/a/b/c' -> ['a', 'b', 'c']
        codigo_a_ruta[int(code)] = nombres    # 'code' arrives as float (1275.0) because of the NaN
    return codigo_a_ruta


def leer_codigos(valor):
    """euroSciVocCode text -> list of integers, keeping the original order.

    The text has JSON list format ('[155, 137]'). A NaN means the
    project carries no codes and becomes an empty list.
    """
    if isinstance(valor, str):
        return json.loads(valor)
    return []


def etiquetar(codigos, codigo_a_ruta):
    """Returns (level 1, level 2) of the FIRST code that reaches level 2 (brief, section 3).

    Codes are scanned in the order they arrive. A code is skipped if it is not
    in the vocabulary (without its path the hierarchy cannot be climbed) or if
    it does not reach level 2 (for example, a root). If no code is valid,
    (None, None) is returned and the project will be discarded.
    """
    for c in codigos:
        ruta = codigo_a_ruta.get(c)  # None if the code is not in the vocabulary
        if ruta is not None and len(ruta) >= 2:
            return ruta[0], ruta[1]  # level-1 and level-2 ancestors
    return None, None


def anadir_etiquetas(projects, scivoc):
    """Copy of projects with three new columns: 'codigos', 'label1' and 'label2'.

    No row is removed: projects without a label are left with label2 = None,
    so we can count how many are discarded and why.
    """
    codigo_a_ruta = construir_diccionario(scivoc)
    resultado = projects.copy()  # we do not modify the original DataFrame
    resultado['codigos'] = resultado['euroSciVocCode'].map(leer_codigos)
    etiquetas = [etiquetar(c, codigo_a_ruta) for c in resultado['codigos']]
    resultado['label1'] = [e[0] for e in etiquetas]  # level-1 area (control, section 4.4)
    resultado['label2'] = [e[1] for e in etiquetas]  # level-2 target label (section 3)
    return resultado


def cargar_datos_etiquetados(data_dir):
    """Shortcut for the notebooks: loads, labels and filters in a single step.

    Returns:
    - data: only the projects with a level-2 label (the working set).
    - projects: all projects, with the label columns added.
    - scivoc: the vocabulary as is.
    """
    projects, scivoc = cargar_datos(data_dir)
    projects = anadir_etiquetas(projects, scivoc)
    data = projects.dropna(subset=['label2']).copy()  # we discard those without a label
    return data, projects, scivoc


# ---------------------------------------------------------------------------
# Train / validation / test split (added in version 2)
# ---------------------------------------------------------------------------

def particionar(data, seed=42, frac_val=0.15, frac_test=0.15):
    """Assigns each project to 'train', 'val' or 'test'. Returns a Series aligned with data.

    Decisions (brief §4.3 and the team's decision on duplicates):
    - Stratified by label2: each class appears in the three sets in the same
      proportion as in the total (important with classes of only 9 projects).
    - By text groups: projects with the SAME summary form a group and all go
      to the same set, so the model is never evaluated on a text identical to one
      it saw during training. No project is removed.
    - Fixed seed: the split is always the same (reproducibility).

    How it is done: one representative per group is taken (its first occurrence), the
    representatives are split with stratified train_test_split and each group follows its representative.
    """
    # Same text -> same group number (factorize numbers the distinct values).
    grupos = pd.Series(pd.factorize(data['summary'])[0], index=data.index)
    rep = data.loc[~grupos.duplicated()]  # one representative per group

    # Step 1: we separate the test set (frac_test of the total), stratifying by the label.
    idx_resto, idx_test = train_test_split(rep.index, test_size=frac_test,
                                           stratify=rep['label2'], random_state=seed)
    # Step 2: from the rest we separate validation. The fraction is rescaled so it is
    # frac_val of the TOTAL and not of the rest (0.15 / 0.85).
    idx_train, idx_val = train_test_split(idx_resto, test_size=frac_val / (1 - frac_test),
                                          stratify=rep.loc[idx_resto, 'label2'], random_state=seed)

    # Each group inherits the set of its representative.
    conjunto_de_grupo = {}
    for nombre, indices in [('train', idx_train), ('val', idx_val), ('test', idx_test)]:
        for g in grupos[indices]:
            conjunto_de_grupo[g] = nombre
    return grupos.map(conjunto_de_grupo)


def guardar_particion(data, conjunto, ruta_csv):
    """Saves projectID -> set to a CSV, so every notebook uses the same split.

    The projectID (stable project identifier) is saved, not the pandas index,
    which could change if the data were loaded in a different way.
    """
    pd.DataFrame({'projectID': data['projectID'], 'conjunto': conjunto}).to_csv(ruta_csv, index=False)


def cargar_particion(data, ruta_csv):
    """Reads the split CSV and returns the set of each project, aligned with data."""
    tabla = pd.read_csv(ruta_csv)
    mapa = dict(zip(tabla['projectID'], tabla['conjunto']))
    conjunto = data['projectID'].map(mapa)
    if conjunto.isna().any():  # safety: every project must have an assigned set
        raise ValueError('There are projects without a set in the saved split')
    return conjunto


# ---------------------------------------------------------------------------
# Text preprocessing for TF-IDF (added in version 2)
# ---------------------------------------------------------------------------

def lematizar(textos, nlp, batch_size=256, n_process=2):
    """Turns each text into a list of clean lemmas (pipeline of Annex A.1 of the brief).

    For each token we require, in this order:
    - is_alpha: letters only (out: punctuation, numbers and mixed tokens like 'H2020');
    - not is_stop: out: the stopwords from spaCy's standard English list;
    - len > 2: out: one- or two-letter tokens.
    and we keep its lowercase lemma (lemmatization: 'cells' -> 'cell', 'organizing' -> 'organize').

    This step treats each document separately and learns NOTHING from the corpus (no
    vocabulary or frequencies), so applying it to all documents before the
    train/val/test split causes no leakage. What does learn from the corpus (vocabulary,
    min_df, max_df, IDF) is fitted later, on train only.
    """
    docs = []
    for doc in nlp.pipe(textos, batch_size=batch_size, n_process=n_process):
        docs.append([t.lemma_.lower() for t in doc
                     if t.is_alpha and not t.is_stop and len(t) > 2])
    return docs


# ---------------------------------------------------------------------------
# Block 4 utilities (added in version 3)
# ---------------------------------------------------------------------------

def cargar_conjunto_trabajo(data_dir):
    """Loads the labeled projects with their set (train/val/test) and their lemmas.

    Uses the files created by 03_particion_tfidf, which are never redone:
    - particion.csv: projectID -> set (the fixed split of the whole project);
    - lemas.csv: projectID -> space-separated lemmas (spaCy preprocessing).
    This way every notebook works with exactly the same data.
    """
    data, projects, scivoc = cargar_datos_etiquetados(data_dir)
    data['conjunto'] = cargar_particion(data, f'{data_dir}/particion.csv')
    lemas = pd.read_csv(f'{data_dir}/lemas.csv', keep_default_na=False)  # empty document -> '' and not NaN
    data['lemas'] = data['projectID'].map(dict(zip(lemas['projectID'], lemas['lemas'])))
    if data['lemas'].isna().any():  # safety: every project must have its lemmas
        raise ValueError('There are projects without lemmas in lemas.csv')
    return data, projects, scivoc


def todas_las_label2(codigos, codigo_a_ruta):
    """Set of ALL the level-2 categories a project belongs to.

    The label uses only the first valid code; here we collect them all. It serves the
    error analysis of the brief (section 3): if the model predicts another category
    that also belongs to the project, the error comes from the ambiguity of the label.
    """
    resultado = set()
    for c in codigos:
        ruta = codigo_a_ruta.get(c)
        if ruta is not None and len(ruta) >= 2:
            resultado.add(ruta[1])
    return resultado


def vector_medio(tokens, kv, dim):
    """Vector of a document = mean of the Word2Vec vectors of its words (Annex A.3).

    - Words not in the Word2Vec vocabulary (OOV) are ignored.
    - If no word of the document is in the vocabulary, a zero vector is
      returned (the document is left "empty"; we count how many there are, as the brief asks).
    """
    vectores = [kv[t] for t in tokens if t in kv]
    if vectores:
        return np.mean(vectores, axis=0)
    return np.zeros(dim, dtype=np.float32)
