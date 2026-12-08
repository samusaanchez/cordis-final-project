"""
datos_v3.py - Carga de los datos, etiqueta, partición, preprocesado y utilidades del Bloque 4.

Versión 3: contiene SIN CAMBIOS todas las funciones de datos_v2.py (que a su vez contiene
sin cambios las de datos.py) y añade:
- cargar_conjunto_trabajo: datos + partición guardada + lemas guardados en un solo paso;
- todas_las_label2: todas las categorías de nivel 2 de un proyecto (para el análisis de errores);
- vector_medio: representación Word2Vec de un documento como media de sus palabras.
Se crea como archivo nuevo para no modificar las versiones anteriores, que usan 01, 02 y 03.

Módulo compartido por todos los notebooks del proyecto. La regla de etiquetado
(enunciado, sección 3) está escrita solo aquí, para que todos los experimentos
usen exactamente la misma etiqueta y no haya copias que puedan divergir.

Los ficheros Excel NO forman parte del repositorio (enunciado, sección 6):
se leen siempre desde una carpeta local que se pasa como argumento.

Uso típico en un notebook:
    import datos_v3 as datos
    data, projects, scivoc = datos.cargar_conjunto_trabajo(DATA_DIR)
"""

import json          # convierte el texto '[155, 137, ...]' de euroSciVocCode en una lista
import numpy as np   # vectores de Word2Vec
import pandas as pd  # lectura de los Excel y manejo de tablas
from sklearn.model_selection import train_test_split  # partición estratificada (la misma función de los labs)


def cargar_datos(data_dir):
    """Lee projects.xlsx y SciVocCodes.xlsx de la carpeta data_dir, sin modificarlos.

    Devuelve dos DataFrames: projects (una fila por proyecto H2020) y
    scivoc (una fila por término del vocabulario EuroSciVoc).
    """
    projects = pd.read_excel(f'{data_dir}/projects.xlsx')
    scivoc = pd.read_excel(f'{data_dir}/SciVocCodes.xlsx')
    return projects, scivoc


def construir_diccionario(scivoc):
    """Diccionario código EuroSciVoc -> lista de nombres de su ruta, de la raíz hacia abajo.

    Ejemplo: 1373 -> ['social sciences', 'sociology'].
    - Solo se usan las filas con 'code': las 3 filas sin código no pueden ser
      citadas por ningún proyecto (comprobado en 01_datos_etiquetas).
    - Se usan los nombres de full_path, no los números de full_code, porque son
      legibles en tablas y gráficas; en las filas con código ambas rutas tienen
      la misma profundidad, así que el nivel obtenido es el mismo.
    """
    con_codigo = scivoc.dropna(subset=['code'])
    codigo_a_ruta = {}
    for code, path in zip(con_codigo['code'], con_codigo['full_path']):
        nombres = path.strip('/').split('/')  # '/a/b/c' -> ['a', 'b', 'c']
        codigo_a_ruta[int(code)] = nombres    # 'code' llega como float (1275.0) por los NaN
    return codigo_a_ruta


def leer_codigos(valor):
    """Texto de euroSciVocCode -> lista de enteros, respetando el orden original.

    El texto tiene formato de lista JSON ('[155, 137]'). Un NaN significa que el
    proyecto no trae ningún código y se convierte en una lista vacía.
    """
    if isinstance(valor, str):
        return json.loads(valor)
    return []


def etiquetar(codigos, codigo_a_ruta):
    """Devuelve (nivel 1, nivel 2) del PRIMER código que llega a nivel 2 (enunciado, sección 3).

    Se recorren los códigos en el orden en que vienen. Se salta un código si no
    está en el vocabulario (sin su ruta no se puede subir por la jerarquía) o si
    no llega a nivel 2 (por ejemplo, una raíz). Si ningún código es válido se
    devuelve (None, None) y el proyecto se descartará.
    """
    for c in codigos:
        ruta = codigo_a_ruta.get(c)  # None si el código no está en el vocabulario
        if ruta is not None and len(ruta) >= 2:
            return ruta[0], ruta[1]  # ancestros de nivel 1 y de nivel 2
    return None, None


def anadir_etiquetas(projects, scivoc):
    """Copia de projects con tres columnas nuevas: 'codigos', 'label1' y 'label2'.

    No elimina ninguna fila: los proyectos sin etiqueta quedan con label2 = None,
    para poder contar cuántos se descartan y por qué.
    """
    codigo_a_ruta = construir_diccionario(scivoc)
    resultado = projects.copy()  # no modificamos el DataFrame original
    resultado['codigos'] = resultado['euroSciVocCode'].map(leer_codigos)
    etiquetas = [etiquetar(c, codigo_a_ruta) for c in resultado['codigos']]
    resultado['label1'] = [e[0] for e in etiquetas]  # área de nivel 1 (control, sección 4.4)
    resultado['label2'] = [e[1] for e in etiquetas]  # etiqueta objetivo de nivel 2 (sección 3)
    return resultado


def cargar_datos_etiquetados(data_dir):
    """Atajo para los notebooks: carga, etiqueta y filtra en un solo paso.

    Devuelve:
    - data: solo los proyectos con etiqueta de nivel 2 (el conjunto de trabajo).
    - projects: todos los proyectos, con las columnas de etiqueta añadidas.
    - scivoc: el vocabulario tal cual.
    """
    projects, scivoc = cargar_datos(data_dir)
    projects = anadir_etiquetas(projects, scivoc)
    data = projects.dropna(subset=['label2']).copy()  # descartamos los que no tienen etiqueta
    return data, projects, scivoc


# ---------------------------------------------------------------------------
# Partición train / validation / test (añadido en la versión 2)
# ---------------------------------------------------------------------------

def particionar(data, seed=42, frac_val=0.15, frac_test=0.15):
    """Asigna cada proyecto a 'train', 'val' o 'test'. Devuelve una Series alineada con data.

    Decisiones (enunciado §4.3 y decisión del equipo sobre duplicados):
    - Estratificada por label2: cada clase aparece en los tres conjuntos en la misma
      proporción que en el total (importante con clases de solo 9 proyectos).
    - Por grupos de texto: los proyectos con el MISMO resumen forman un grupo y van todos
      al mismo conjunto, para que el modelo nunca se evalúe sobre un texto idéntico a uno
      que ha visto al entrenar. No se elimina ningún proyecto.
    - Semilla fija: la partición es siempre la misma (reproducibilidad).

    Cómo se hace: se toma un representante por grupo (su primera aparición), se reparten
    los representantes con train_test_split estratificado y cada grupo sigue a su representante.
    """
    # Mismo texto -> mismo número de grupo (factorize numera los valores distintos).
    grupos = pd.Series(pd.factorize(data['summary'])[0], index=data.index)
    rep = data.loc[~grupos.duplicated()]  # un representante por grupo

    # Paso 1: separamos el test (frac_test del total), estratificando por la etiqueta.
    idx_resto, idx_test = train_test_split(rep.index, test_size=frac_test,
                                           stratify=rep['label2'], random_state=seed)
    # Paso 2: del resto separamos validación. Se reescala la fracción para que sea
    # frac_val del TOTAL y no del resto (0.15 / 0.85).
    idx_train, idx_val = train_test_split(idx_resto, test_size=frac_val / (1 - frac_test),
                                          stratify=rep.loc[idx_resto, 'label2'], random_state=seed)

    # Cada grupo hereda el conjunto de su representante.
    conjunto_de_grupo = {}
    for nombre, indices in [('train', idx_train), ('val', idx_val), ('test', idx_test)]:
        for g in grupos[indices]:
            conjunto_de_grupo[g] = nombre
    return grupos.map(conjunto_de_grupo)


def guardar_particion(data, conjunto, ruta_csv):
    """Guarda projectID -> conjunto en un CSV, para que todos los notebooks usen la misma partición.

    Se guarda el projectID (identificador estable del proyecto) y no el índice de pandas,
    que podría cambiar si se cargan los datos de otra forma.
    """
    pd.DataFrame({'projectID': data['projectID'], 'conjunto': conjunto}).to_csv(ruta_csv, index=False)


def cargar_particion(data, ruta_csv):
    """Lee el CSV de la partición y devuelve el conjunto de cada proyecto, alineado con data."""
    tabla = pd.read_csv(ruta_csv)
    mapa = dict(zip(tabla['projectID'], tabla['conjunto']))
    conjunto = data['projectID'].map(mapa)
    if conjunto.isna().any():  # protección: todos los proyectos deben tener conjunto asignado
        raise ValueError('Hay proyectos sin conjunto en la partición guardada')
    return conjunto


# ---------------------------------------------------------------------------
# Preprocesado del texto para TF-IDF (añadido en la versión 2)
# ---------------------------------------------------------------------------

def lematizar(textos, nlp, batch_size=256, n_process=2):
    """Convierte cada texto en una lista de lemas limpios (pipeline del Anexo A.1 del enunciado).

    Para cada token se exige, en este orden:
    - is_alpha: solo letras (fuera puntuación, números y tokens mixtos como 'H2020');
    - not is_stop: fuera las stopwords de la lista estándar de spaCy para inglés;
    - len > 2: fuera tokens de una o dos letras.
    y se guarda su lema en minúsculas (lematización: 'cells' -> 'cell', 'organizing' -> 'organize').

    Este paso trata cada documento por separado y NO aprende nada del corpus (no hay
    vocabulario ni frecuencias), así que aplicarlo a todos los documentos antes de
    separar train/val/test no produce fuga. Lo que sí se aprende del corpus (vocabulario,
    min_df, max_df, IDF) se ajusta después, solo con train.
    """
    docs = []
    for doc in nlp.pipe(textos, batch_size=batch_size, n_process=n_process):
        docs.append([t.lemma_.lower() for t in doc
                     if t.is_alpha and not t.is_stop and len(t) > 2])
    return docs


# ---------------------------------------------------------------------------
# Utilidades del Bloque 4 (añadido en la versión 3)
# ---------------------------------------------------------------------------

def cargar_conjunto_trabajo(data_dir):
    """Carga los proyectos etiquetados con su conjunto (train/val/test) y sus lemas.

    Usa los ficheros que creó 03_particion_tfidf y que nunca se rehacen:
    - particion.csv: projectID -> conjunto (la partición fija de todo el proyecto);
    - lemas.csv: projectID -> lemas separados por espacios (preprocesado de spaCy).
    Así todos los notebooks trabajan exactamente con los mismos datos.
    """
    data, projects, scivoc = cargar_datos_etiquetados(data_dir)
    data['conjunto'] = cargar_particion(data, f'{data_dir}/particion.csv')
    lemas = pd.read_csv(f'{data_dir}/lemas.csv', keep_default_na=False)  # documento vacío -> '' y no NaN
    data['lemas'] = data['projectID'].map(dict(zip(lemas['projectID'], lemas['lemas'])))
    if data['lemas'].isna().any():  # protección: todos los proyectos deben tener sus lemas
        raise ValueError('Hay proyectos sin lemas en lemas.csv')
    return data, projects, scivoc


def todas_las_label2(codigos, codigo_a_ruta):
    """Conjunto de TODAS las categorías de nivel 2 a las que pertenece un proyecto.

    La etiqueta usa solo el primer código válido; aquí se recogen todos. Sirve para el
    análisis de errores del enunciado (sección 3): si el modelo predice otra categoría
    que también es del proyecto, el error se debe a la ambigüedad de la etiqueta.
    """
    resultado = set()
    for c in codigos:
        ruta = codigo_a_ruta.get(c)
        if ruta is not None and len(ruta) >= 2:
            resultado.add(ruta[1])
    return resultado


def vector_medio(tokens, kv, dim):
    """Vector de un documento = media de los vectores Word2Vec de sus palabras (Anexo A.3).

    - Las palabras que no están en el vocabulario de Word2Vec (OOV) se ignoran.
    - Si ninguna palabra del documento está en el vocabulario, se devuelve un vector de
      ceros (el documento queda "vacío"; se cuenta cuántos hay, como pide el enunciado).
    """
    vectores = [kv[t] for t in tokens if t in kv]
    if vectores:
        return np.mean(vectores, axis=0)
    return np.zeros(dim, dtype=np.float32)
