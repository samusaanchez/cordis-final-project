"""
datos_v2.py - Data loading, label, split and preprocessing for the CORDIS project.

Version 2 of datos.py: it contains exactly the same loading and labeling
functions (with no changes) and adds the train/validation/test split and the
preprocessing for TF-IDF. Created as a new file so datos.py, used by 01 and 02,
is not modified.

Module shared by every notebook in the project. The labeling rule
(brief, section 3) is written only here, so that all experiments
use exactly the same label and no diverging copies can exist.

The Excel files are NOT part of the repository (brief, section 6):
they are always read from a local folder passed as an argument.

Typical use in a notebook:
    import datos_v2 as datos
    data, projects, scivoc = datos.cargar_datos_etiquetados(DATA_DIR)
    data['conjunto'] = datos.cargar_particion(data, f'{DATA_DIR}/particion.csv')
"""

import json          # turns the '[155, 137, ...]' text of euroSciVocCode into a list
import pandas as pd  # Excel reading and table handling
from sklearn.model_selection import train_test_split  # stratified split (the same function from the labs)


def cargar_datos(data_dir):
    """Reads projects.xlsx and SciVocCodes.xlsx from the data_dir folder, unmodified.

    Returns two DataFrames: projects (one row per H2020 project) and
    scivoc (one row per EuroSciVoc vocabulary term).
    """
    projects = pd.read_excel(f'{data_dir}/projects.xlsx')
    scivoc = pd.read_excel(f'{data_dir}/SciVocCodes.xlsx')
    return projects, scivoc


def construir_diccionario(scivoc):
    """Dictionary EuroSciVoc code -> list of path names, from the root downwards.

    Example: 1373 -> ['social sciences', 'sociology'].
    - Only rows with 'code' are used: the 3 rows without a code cannot be
      cited by any project (checked in 01_datos_etiquetas).
    - We use the full_path names, not the full_code numbers, because they are
      readable in tables and plots; in the rows with a code both paths have
      the same depth, so the resulting level is the same.
    """
    con_codigo = scivoc.dropna(subset=['code'])
    codigo_a_ruta = {}
    for code, path in zip(con_codigo['code'], con_codigo['full_path']):
        nombres = path.strip('/').split('/')  # '/a/b/c' -> ['a', 'b', 'c']
        codigo_a_ruta[int(code)] = nombres    # 'code' arrives as float (1275.0) because of NaNs
    return codigo_a_ruta


def leer_codigos(valor):
    """euroSciVocCode text -> list of ints, keeping the original order.

    The text is formatted as a JSON list ('[155, 137]'). A NaN means the
    project has no codes and becomes an empty list.
    """
    if isinstance(valor, str):
        return json.loads(valor)
    return []


def etiquetar(codigos, codigo_a_ruta):
    """Returns (level 1, level 2) of the FIRST code that reaches level 2 (brief, section 3).

    Codes are walked in the order they arrive. A code is skipped if it is not
    in the vocabulary (without its path you cannot climb the hierarchy) or if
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

    No row is removed: projects without a label keep label2 = None,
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
    """Shortcut for the notebooks: load, label and filter in one step.

    Returns:
    - data: only the projects with a level-2 label (the working set).
    - projects: all projects, with the label columns added.
    - scivoc: the vocabulary as it is.
    """
    projects, scivoc = cargar_datos(data_dir)
    projects = anadir_etiquetas(projects, scivoc)
    data = projects.dropna(subset=['label2']).copy()  # we discard the ones without a label
    return data, projects, scivoc


# ---------------------------------------------------------------------------
# Train / validation / test split (added in version 2)
# ---------------------------------------------------------------------------

def particionar(data, seed=42, frac_val=0.15, frac_test=0.15):
    """Assigns each project to 'train', 'val' or 'test'. Returns a Series aligned with data.

    Decisions (brief §4.3 and the team decision on duplicates):
    - Stratified by label2: each class appears in the three sets in the same
      proportion as in the total (important with classes of only 9 projects).
    - By text groups: projects with the SAME summary form a group and all go to
      the same set, so the model is never evaluated on a text identical to one
      it saw in training. No project is removed.
    - Fixed seed: the split is always the same (reproducibility).

    How it works: one representative per group is taken (its first occurrence),
    the representatives are split with stratified train_test_split, and each
    group follows its representative.
    """
    # Same text -> same group number (factorize numbers the distinct values).
    grupos = pd.Series(pd.factorize(data['summary'])[0], index=data.index)
    rep = data.loc[~grupos.duplicated()]  # one representative per group

    # Step 1: split off the test set (frac_test of the total), stratifying by the label.
    idx_resto, idx_test = train_test_split(rep.index, test_size=frac_test,
                                           stratify=rep['label2'], random_state=seed)
    # Step 2: from the remainder, split off validation. The fraction is rescaled so it
    # is frac_val of the TOTAL and not of the remainder (0.15 / 0.85).
    idx_train, idx_val = train_test_split(idx_resto, test_size=frac_val / (1 - frac_test),
                                          stratify=rep.loc[idx_resto, 'label2'], random_state=seed)

    # Each group inherits its representative's set.
    conjunto_de_grupo = {}
    for nombre, indices in [('train', idx_train), ('val', idx_val), ('test', idx_test)]:
        for g in grupos[indices]:
            conjunto_de_grupo[g] = nombre
    return grupos.map(conjunto_de_grupo)


def guardar_particion(data, conjunto, ruta_csv):
    """Saves projectID -> set to a CSV, so every notebook uses the same split.

    The projectID (stable project identifier) is saved rather than the pandas
    index, which could change if the data is loaded in a different way.
    """
    pd.DataFrame({'projectID': data['projectID'], 'conjunto': conjunto}).to_csv(ruta_csv, index=False)


def cargar_particion(data, ruta_csv):
    """Reads the split CSV and returns each project's set, aligned with data."""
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
    """Turns each text into a list of clean lemmas (pipeline from Annex A.1 of the brief).

    For each token we require, in this order:
    - is_alpha: letters only (out: punctuation, numbers and mixed tokens like 'H2020');
    - not is_stop: out: the stopwords from spaCy's standard English list;
    - len > 2: out: one- or two-letter tokens.
    and we keep its lemma in lowercase (lemmatization: 'cells' -> 'cell', 'organizing' -> 'organize').

    This step treats each document separately and learns NOTHING from the corpus
    (no vocabulary or frequencies), so applying it to all documents before
    splitting train/val/test causes no leakage. What does get learned from the
    corpus (vocabulary, min_df, max_df, IDF) is fitted afterwards, on train only.
    """
    docs = []
    for doc in nlp.pipe(textos, batch_size=batch_size, n_process=n_process):
        docs.append([t.lemma_.lower() for t in doc
                     if t.is_alpha and not t.is_stop and len(t) > 2])
    return docs
