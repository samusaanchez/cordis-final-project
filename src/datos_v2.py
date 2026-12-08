"""
datos_v2.py - Carga de los datos, etiqueta, partición y preprocesado del proyecto CORDIS.

Versión 2 de datos.py: contiene exactamente las mismas funciones de carga y etiquetado
(sin ningún cambio) y añade la partición train/validation/test y el preprocesado para
TF-IDF. Se crea como archivo nuevo para no modificar datos.py, que usan 01 y 02.

Módulo compartido por todos los notebooks del proyecto. La regla de etiquetado
(enunciado, sección 3) está escrita solo aquí, para que todos los experimentos
usen exactamente la misma etiqueta y no haya copias que puedan divergir.

Los ficheros Excel NO forman parte del repositorio (enunciado, sección 6):
se leen siempre desde una carpeta local que se pasa como argumento.

Uso típico en un notebook:
    import datos_v2 as datos
    data, projects, scivoc = datos.cargar_datos_etiquetados(DATA_DIR)
    data['conjunto'] = datos.cargar_particion(data, f'{DATA_DIR}/particion.csv')
"""

import json          # convierte el texto '[155, 137, ...]' de euroSciVocCode en una lista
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
