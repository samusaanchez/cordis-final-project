"""
datos.py - Loading the CORDIS project data and building the label.

Module shared by every notebook in the project. The labeling rule
(brief, section 3) is written only here, so that all experiments
use exactly the same label and no diverging copies can exist.

The Excel files are NOT part of the repository (brief, section 6):
they are always read from a local folder passed as an argument.

Typical use in a notebook:
    import datos
    data, projects, scivoc = datos.cargar_datos_etiquetados(DATA_DIR)
"""

import json          # turns the '[155, 137, ...]' text of euroSciVocCode into a list
import pandas as pd  # Excel reading and table handling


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
