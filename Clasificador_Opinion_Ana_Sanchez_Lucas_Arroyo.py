#! /usr/bin/python3
# -*- coding: utf-8 -*-

# Autores: Lucas Arroyo y Ana Sánchez
# Fecha última versión: 10-05-2026

# Clasificador de opinión de reseñas en inglés

########################
# Descripción del funcionamiento
#
# Este programa construye, analiza y evalúa un clasificador lineal de opinión
# para reseñas de cine en inglés. Dado el texto de una reseña, el clasificador
# determina si la opinión expresada es positiva o negativa.
#
# Para ello se utiliza un lexicón de opinión (listas de palabras positivas y
# negativas) que permite extraer las características de cada reseña: qué
# palabras del lexicón aparecen y cuántas hay de cada tipo.
#
# Datos de entrada:
#   - Opiniones_positivas.txt: 12.834 reseñas positivas (una por línea)
#   - Opiniones_negativas.txt: 12.873 reseñas negativas (una por línea)
#   - positivos.json: lista de 2.006 palabras positivas del lexicón de opinión
#   - negativos.json: lista de 4.783 palabras negativas del lexicón de opinión
#
# Datos de salida:
#   - Etiqueta predicha ('positiva' o 'negativa') para cualquier reseña
#
# Ejemplo:
#   entrada: "This movie is wonderful, brilliant acting and a beautiful story"
#   salida:  'positiva'
#
#   entrada: "Terrible film, boring plot and awful performances"
#   salida:  'negativa'
#
########################
########################
# algoritmo
# FASE I: DATOS
# 1.    cargar los datos (reseñas y lexicón)
# 2.    etiquetar los datos (asociar cada reseña con su opinión)
# 3.    crear corpus de opiniones (unir, mezclar)
# FASE II: CARACTERÍSTICAS
# 4.    extractor de características (palabras del lexicón presentes en la reseña)
# 5.    crear corpus de características (aplicar extractor al corpus)
# 6.    dividir los corpus (75% entreno, 15% prueba, 10% testeo)
# FASE III: ENTRENAMIENTO Y MODELO
# 7.    entrenar el algoritmo (con subcorpus de entreno)
# 8.    probar el clasificador (predecir reseñas sueltas)
# FASE IV: ANÁLISIS Y AJUSTE
# 9.    corrección del clasificador en desarrollo (accuracy sobre prueba)
# 10.   analizar errores (recoger y mostrar predicciones incorrectas)
# 11.   características más informativas (show_most_informative_features)
# FASE V: EVALUACIÓN
# 12.   corrección (accuracy sobre testeo)
# 13.   precisión
# 14.   cobertura
# 15.   valor f1
# 16.   matriz de confusión
####################################

###############################
# importar paquetes y módulos #
###############################
import sys
import json
import time
from os.path import dirname, realpath
from pprint import pprint
import random
import nltk
from nltk import NaiveBayesClassifier
import nltk.classify.util
from nltk.metrics.scores import accuracy, precision, recall, f_measure
from nltk.metrics import ConfusionMatrix


##########################################################
# definición de funciones para construir el clasificador #
##########################################################


def cargar_texto(nombre_archivo):
    """
    Carga un archivo de texto y devuelve una lista de strings (una por línea).

    :param nombre_archivo: El nombre del archivo
    :type nombre_archivo: string
    :return: lista de líneas del archivo
    :rtype: lista de strings
    """
    sistema_operativo = sys.platform
    barra = '\\' if sistema_operativo == 'win32' else '/'
    directorio = dirname(realpath(__file__)) + barra
    ruta_archivo = directorio + nombre_archivo
    with open(ruta_archivo, mode='r', encoding='utf-8') as archivo_texto:
        texto = archivo_texto.read().splitlines()
    return texto


def cargar_json(nombre_archivo):
    """
    Carga un archivo JSON y devuelve su contenido como lista.

    :param nombre_archivo: El nombre del archivo JSON
    :type nombre_archivo: string
    :return: contenido del archivo JSON
    :rtype: lista
    """
    sistema_operativo = sys.platform
    barra = '\\' if sistema_operativo == 'win32' else '/'
    directorio = dirname(realpath(__file__)) + barra
    ruta_archivo = directorio + nombre_archivo
    with open(ruta_archivo, mode='r', encoding='utf-8') as archivo_json:
        datos = json.load(archivo_json)
    return datos


def etiquetar_datos(datos_sin_etiquetar, etiqueta):
    """
    Asocia cada elemento de una lista con una etiqueta.

    :param datos_sin_etiquetar: lista de reseñas
    :type datos_sin_etiquetar: lista de strings
    :param etiqueta: la etiqueta a asignar ('positiva' o 'negativa')
    :type etiqueta: string
    :return: lista de tuplas (reseña, etiqueta)
    :rtype: lista de tuplas
    """
    datos_etiquetados = []
    for dato in datos_sin_etiquetar:
        datos_etiquetados.append((dato, etiqueta))
    return datos_etiquetados


def crear_corpus_inicial(positivas_etiquetadas, negativas_etiquetadas):
    """
    Une las reseñas positivas y negativas etiquetadas en un solo corpus
    y lo mezcla aleatoriamente.

    :param positivas_etiquetadas: lista de tuplas (reseña, 'positiva')
    :param negativas_etiquetadas: lista de tuplas (reseña, 'negativa')
    :return: corpus mezclado
    :rtype: lista de tuplas
    """
    corpus_inicial = []
    for par in positivas_etiquetadas:
        corpus_inicial.append(par)
    for par in negativas_etiquetadas:
        corpus_inicial.append(par)
    random.seed(42)
    random.shuffle(corpus_inicial)
    return corpus_inicial


def extractor_caracteristicas(resena, palabras_positivas, palabras_negativas):
    """
    Extrae las características de una reseña usando el lexicón de opinión.

    :param resena: texto de la reseña
    :type resena: string
    :param palabras_positivas: conjunto de palabras positivas del lexicón
    :type palabras_positivas: set
    :param palabras_negativas: conjunto de palabras negativas del lexicón
    :type palabras_negativas: set
    :return: diccionario con las características extraídas
    :rtype: dict
    """
    global i
    vector = {}

    # Tokenizamos: pasamos a minúscula y separamos
    texto_minus = resena.lower()
    palabras_resena = texto_minus.split()

    # Convertimos a set para reducir el tiempo de búsqueda. Además, esto permite hacer intersecciones con "&"
    set_resena = set(palabras_resena)

    # CARACTERÍSTICA 1: conteo de palabras positivas
    # Cuántas palabras del lexicón positivo aparecen en la reseña
    positivas_encontradas = set_resena & palabras_positivas
    vector['num_positivas'] = len(positivas_encontradas)

    # CARACTERÍSTICA 2: conteo de palabras negativas
    # Cuántas palabras del lexicón negativo aparecen en la reseña
    negativas_encontradas = set_resena & palabras_negativas
    vector['num_negativas'] = len(negativas_encontradas)


    # CARACTERÍSTICA 3: presencia de cada palabra del lexicón
    # Para cada palabra positiva o negativa que aparece en la reseña,
    # marcamos True. Esto permite al clasificador aprender qué palabras
    # concretas son más discriminantes (ej: 'masterpiece' > positiva)
    for palabra in positivas_encontradas:
        vector[f'contiene({palabra})'] = True
    for palabra in negativas_encontradas:
        vector[f'contiene({palabra})'] = True

    # CARACTERÍSTICA 4: bigramas significativos
    # Creamos bigramas de la reseña
    bigramas_resena = set()
    for i in range(len(palabras_resena) - 1):
        bigramas_resena.add((palabras_resena[i], palabras_resena[i + 1]))

    # Bigramas típicamente positivos (ratios altos en reseñas positivas)
    bigramas_positivos = {
        ('highly', 'recommended'), ('well', 'worth'), ('definitely', 'worth'),
        ('excellent', 'movie'), ('excellent', 'film'), ('excellent', 'job'),
        ('wonderful', 'film'), ('wonderful', 'movie'), ('loved', 'this'),
        ('is', 'perfect'), ('is', 'wonderful'), ('is', 'terrific'),
        ('very', 'enjoyable'), ('first', 'rate'), ('a', 'masterpiece'),
        ('a', 'delightful'), ('favorite', 'movies'), ('all', 'ages'),
    }

    # Bigramas típicamente negativos (ratios altos en reseñas negativas)
    bigramas_negativos = {
        ('worst', 'movie'), ('worst', 'film'), ('worst', 'films'),
        ('worst', 'movies'), ('terrible', 'movie'), ('terrible', 'film'),
        ('this', 'crap'), ('this', 'garbage'), ('this', 'mess'),
        ('this', 'turkey'), ('just', 'awful'), ('just', 'bad'),
        ('is', 'awful'), ('waste', 'your'), ('waste', 'of'),
        ('avoid', 'at'), ('save', 'this'), ('only', 'redeeming'),
        ('not', 'funny'), ('no', 'sense'), ('bad', 'bad'),
    }

    # Contamos cuántos bigramas de cada tipo aparecen
    bg_pos_encontrados = bigramas_resena & bigramas_positivos
    bg_neg_encontrados = bigramas_resena & bigramas_negativos
    vector['bigramas_positivos'] = len(bg_pos_encontrados)
    vector['bigramas_negativos'] = len(bg_neg_encontrados)

    # Presencia de bigramas concretos más discriminantes
    for bg in bg_pos_encontrados:
        vector[f'bigrama({bg[0]}_{bg[1]})'] = True
    for bg in bg_neg_encontrados:
        vector[f'bigrama({bg[0]}_{bg[1]})'] = True

    #CARACTERÍSTICA 5: negación seguida de palabra del lexicón
    # "not good" debería pesar como negativo, "not bad" como positivo
    negaciones = {'not', 'no', 'never'}
    for i in range(len(palabras_resena) - 1):
        if palabras_resena[i] in negaciones:
            siguiente = palabras_resena[i + 1]
            if siguiente in palabras_positivas:
                vector[f'negacion+pos({siguiente})'] = True
            if siguiente in palabras_negativas:
                vector[f'negacion+neg({siguiente})'] = True


    #CARACTERÍSTICA 6: primera y última palabra
    if len(palabras_resena)>0:
        primera = palabras_resena[0]
        ultima = palabras_resena[-1]
        vector[f'primera({primera})'] = True
        vector[f'ultima({ultima})'] = True

    #CARACTERÍSTICA 7: palabras contraste
    palabras_contraste = False
    contrastes = ['but','however','although','yet']
    for i in palabras_resena:
        if i in contrastes:
            palabras_contraste = True
            break
    vector['palabras contraste'] = palabras_contraste

    #CARACTERÍSTICA 8: recomendaciones
    recomendada = False
    frases_recomendacion = ["must see", "highly recommend","recommend it","worth watching"]
    resena_low = texto_minus
    for frase in frases_recomendacion:
        if frase in resena_low:
            recomendada = True
            break
    vector["recomienda_película"] = recomendada


    return vector


def crear_corpus_caracteristicas(corpus_opiniones, palabras_positivas, palabras_negativas):
    """
    Aplica el extractor de características a cada reseña del corpus.

    :param corpus_opiniones: lista de tuplas (reseña, etiqueta)
    :param palabras_positivas: conjunto de palabras positivas del lexicón
    :param palabras_negativas: conjunto de palabras negativas del lexicón
    :return: lista de tuplas (vector_características, etiqueta)
    :rtype: lista de tuplas
    """
    corpus_caracteristicas_ = []
    for (resena, tag) in corpus_opiniones:
        vector = extractor_caracteristicas(resena, palabras_positivas, palabras_negativas)
        corpus_caracteristicas_.append((vector, tag))
    return corpus_caracteristicas_


def dividir_corpus(corpus):
    """
    Divide el corpus en tres partes: entreno (75%), prueba (15%), testeo (10%).

    :param corpus: el corpus a dividir
    :type corpus: lista
    :return: tres subcorpus (entreno, prueba, testeo)
    :rtype: tupla de tres listas
    """
    corte01 = int(len(corpus) * 0.75)
    corte02 = int(len(corpus) * 0.90)
    corpus_entren_parte01 = corpus[:corte01]
    corpus_entren_parte02 = corpus[corte01:corte02]
    corpus_entren_parte03 = corpus[corte02:]
    return corpus_entren_parte01, corpus_entren_parte02, corpus_entren_parte03


def sacar_conj(corpus, clf):
    """
    Genera los conjuntos de referencia y de test para calcular
    precisión, cobertura y F1.

    :param corpus: corpus de características etiquetado
    :param clf: clasificador entrenado
    :return: conjuntos de referencia y test para positiva y negativa
    :rtype: tupla de cuatro sets
    """
    conj_ref_pos = set()
    conj_ref_neg = set()
    conj_test_pos = set()
    conj_test_neg = set()
    for indice, (vector, tag) in enumerate(corpus):
        if tag == 'positiva':
            conj_ref_pos.add(indice)
        else:
            conj_ref_neg.add(indice)
    for indice, (vector, tag) in enumerate(corpus):
        if clf.classify(vector) == 'positiva':
            conj_test_pos.add(indice)
        else:
            conj_test_neg.add(indice)
    return conj_ref_pos, conj_ref_neg, conj_test_pos, conj_test_neg


def analizar_errores(clf, subcorpus_opiniones, palabras_positivas, palabras_negativas, max_errores=20):
    """
    Recoge y muestra los errores del clasificador.

    :param clf: clasificador entrenado
    :param subcorpus_opiniones: subcorpus de opiniones etiquetadas
    :param palabras_positivas: conjunto de palabras positivas del lexicón
    :param palabras_negativas: conjunto de palabras negativas del lexicón
    :param max_errores: número máximo de errores a mostrar
    """
    errores = []
    for (resena, etiqueta_real) in subcorpus_opiniones:
        vector = extractor_caracteristicas(resena, palabras_positivas, palabras_negativas)
        prediccion = clf.classify(vector)
        if prediccion != etiqueta_real:
            errores.append((resena, etiqueta_real, prediccion))

    print(f'  Errores: {len(errores)} de {len(subcorpus_opiniones)}')

    # Mostramos los primeros errores (solo un fragmento de la reseña, para no saturar el terminal)
    print(f'\n  Primeros {min(max_errores, len(errores))} errores:')
    for resena, real, pred in errores[:max_errores]:
        fragmento = resena[:50] + '...' if len(resena) > 50 else resena
        print(f'    real: {real:>9} | predicho: {pred:>9} | "{fragmento}"')

    return errores


def evaluar_clasificador(nombre_clf, clf, subcorpus_testeo_caract):
    """
    Evalúa un clasificador calculando corrección, precisión, cobertura,
    F1 y matriz de confusión.

    :param nombre_clf: nombre del clasificador (para imprimir)
    :param clf: clasificador entrenado
    :param subcorpus_testeo_caract: subcorpus de testeo con características
    """
    # Corrección
    lista_referencia = [tag for (vector, tag) in subcorpus_testeo_caract]
    lista_testeo = [clf.classify(vector) for (vector, tag) in subcorpus_testeo_caract]
    correccion_evaluacion = accuracy(lista_referencia, lista_testeo)
    print(f'  Corrección: {correccion_evaluacion:.4f} ({correccion_evaluacion*100:.2f}%)')

    # Precisión, cobertura y F1
    conj_ref_pos, conj_ref_neg, conj_test_pos, conj_test_neg = sacar_conj(subcorpus_testeo_caract, clf)

    precision_pos = precision(conj_ref_pos, conj_test_pos)
    recall_pos = recall(conj_ref_pos, conj_test_pos)
    f1_pos = f_measure(conj_ref_pos, conj_test_pos)

    precision_neg = precision(conj_ref_neg, conj_test_neg)
    recall_neg = recall(conj_ref_neg, conj_test_neg)
    f1_neg = f_measure(conj_ref_neg, conj_test_neg)

    print(f'\n  {"":>12} {"Precisión":>10} {"Recall":>10} {"F1":>10}')
    print(f'  {"-"*42}')
    print(f'  {"Positiva":>12} {precision_pos:>10.4f} {recall_pos:>10.4f} {f1_pos:>10.4f}')
    print(f'  {"Negativa":>12} {precision_neg:>10.4f} {recall_neg:>10.4f} {f1_neg:>10.4f}')

    # Matriz de confusión
    print(f'\n  Matriz de confusión:')
    cm = ConfusionMatrix(lista_referencia, lista_testeo)
    print(cm)

    return correccion_evaluacion


##########################################################
# programa principal o llamada a las funciones
##########################################################
if __name__ == '__main__':

    print(f'\n## PROGRAMA EN CONSTRUCCIÓN... ##\n')


    print(f'\n## FASE I: DATOS ##\n')

    t_inicio = time.time()

    # 1. Cargar las reseñas
    opiniones_positivas = cargar_texto('Opiniones_positivas.txt')
    opiniones_negativas = cargar_texto('Opiniones_negativas.txt')
    print(f'  Reseñas positivas cargadas: {len(opiniones_positivas)}')
    print(f'  Reseñas negativas cargadas: {len(opiniones_negativas)}')

    # Cargar el lexicón de opinión y convertirlo a set (búsqueda rápida)
    lista_positivos = cargar_json('positivos.json')
    lista_negativos = cargar_json('negativos.json')
    palabras_positivas = set(lista_positivos)
    palabras_negativas = set(lista_negativos)
    print(f'  Palabras positivas en lexicón: {len(palabras_positivas)}')
    print(f'  Palabras negativas en lexicón: {len(palabras_negativas)}')

    # 2. Etiquetar los datos
    positivas_etiquetadas = etiquetar_datos(opiniones_positivas, 'positiva')
    negativas_etiquetadas = etiquetar_datos(opiniones_negativas, 'negativa')

    # 3. Crear corpus de opiniones
    corpus_opiniones = crear_corpus_inicial(positivas_etiquetadas, negativas_etiquetadas)
    print(f'  Corpus total: {len(corpus_opiniones)}')

    t_datos = time.time()
    print(f'\n  Tiempo carga de datos: {t_datos - t_inicio:.2f}s')


    print(f'\n## FASE II: CARACTERÍSTICAS ##\n')

    # 4. Extractor de características (prueba con una reseña)
    resena_prueba_pos = "This movie is wonderful, brilliant acting and a beautiful story"
    resena_prueba_neg = "Terrible film, boring plot and awful performances"
    print(f'  Prueba positiva: {extractor_caracteristicas(resena_prueba_pos, palabras_positivas, palabras_negativas)}')
    print(f'  Prueba negativa: {extractor_caracteristicas(resena_prueba_neg, palabras_positivas, palabras_negativas)}')

    # 5. Crear corpus de características
    t_caract_inicio = time.time()
    corpus_caracteristicas = crear_corpus_caracteristicas(corpus_opiniones, palabras_positivas, palabras_negativas)
    t_caract_fin = time.time()
    print(f'\n  Corpus de características creado: {len(corpus_caracteristicas)} elementos')
    print(f'  Tiempo de creación del corpus de características: {t_caract_fin - t_caract_inicio:.2f}s')

    # 6. Dividir los corpus
    subcorpus_entreno_opiniones, subcorpus_prueba_opiniones, subcorpus_testeo_opiniones = dividir_corpus(corpus_opiniones)
    subcorpus_entreno_caract, subcorpus_prueba_caract, subcorpus_testeo_caract = dividir_corpus(corpus_caracteristicas)
    print(f'  Entreno: {len(subcorpus_entreno_caract)} | Prueba: {len(subcorpus_prueba_caract)} | Testeo: {len(subcorpus_testeo_caract)}')


    print(f'\n## FASE III: ENTRENAMIENTO Y MODELO ##\n')

    # 7. Entrenar el algoritmo
    t_entreno_inicio = time.time()
    modelo_nb = NaiveBayesClassifier.train(subcorpus_entreno_caract)
    t_entreno_fin = time.time()
    print(f'  Modelo NaiveBayes entrenado en {t_entreno_fin - t_entreno_inicio:.2f}s')

    # 8. Probar el clasificador con reseñas sueltas
    print(f'\n  Pruebas manuales:')
    resenas_prueba = [
        "This movie is wonderful, brilliant acting and a beautiful story",
        "Terrible film, boring plot and awful performances",
        "Not bad, but not great either. Some good moments.",
        "A masterpiece of cinema, truly outstanding and moving",
    ]
    for r in resenas_prueba:
        vector = extractor_caracteristicas(r, palabras_positivas, palabras_negativas)
        prediccion = modelo_nb.classify(vector)
        fragmento = r[:60] + '...' if len(r) > 60 else r
        print(f'    "{fragmento}" > {prediccion}')


    print(f'\n## FASE IV: ANÁLISIS Y AJUSTE ##\n')

    # 9. Corrección del clasificador en desarrollo
    correccion_prueba = nltk.classify.util.accuracy(modelo_nb, subcorpus_prueba_caract)
    print(f'  Corrección en prueba: {correccion_prueba:.4f} ({correccion_prueba*100:.2f}%)')

    # 10. Analizar errores
    print()
    errores = analizar_errores(modelo_nb, subcorpus_prueba_opiniones, palabras_positivas, palabras_negativas)

    # 11. Características más informativas
    print()
    modelo_nb.show_most_informative_features(15)


    print(f'\n## FASE V: EVALUACIÓN ##\n')

    correccion_final = evaluar_clasificador('NaiveBayes', modelo_nb, subcorpus_testeo_caract)


    # Tiempo total

    t_fin = time.time()
    print(f'\n  Tiempo total de ejecución: {t_fin - t_inicio:.2f}s')

    # Reflexiones

    print(f'-' * 50)
    print(f'\n## REFLEXIONES DE LOS ANÁLISIS Y SUGERENCIAS: ##\n')
    print("""
  1. ANÁLISIS DE ERRORES:
     - Las reseñas más difíciles de analizar son las que mezclan opiniones positivas y
       negativas (por ejemplo: "Great acting but terrible script"). El clasificador
       suma palabras de ambos tipos y puede equivocarse.
     - Las reseñas con sarcasmo o ironía (por ejemplo, "Everyone should totally see this movie! (...)"  son especialmente problemáticas
       porque usan palabras positivas con intención negativa.
     - Las reseñas muy cortas tienen pocas palabras del lexicón, lo que dificulta la clasificación.
     - Las reseñas con "but" o "however" suelen dar problemas. 
     - Las palabras ambiguas hace que empeore el modelo, puesto que dificulta la clasificación.
     
  2. CARACTERÍSTICAS MÁS INFORMATIVAS:
     - El conteo de palabras positivas y negativas es la característica base del clasificador
     - Contiene(palabra), que mide las presencia de palabras concretas de los lexicones en la reseña,
       es también iluminadora:  palabras como "superbly", "masterpiece", "waste" o "awful" 
       tienen ratios de discriminación muy altos (>30:1).
     - El análisis de bigramas aporta contexto que las palabras sueltas no captan. "worst movie" es más discriminante que "worst" solo.
     - También hemos añadido una característica para capturar inversiones de sentimiento ("not good" debería ser negativo y "not bad" positivo)
     - La característica de capturar la primera y la última letra ha hecho que la corrección aumente, esto es porque algunas de las reseñas empiezan o terminan con palabras muy destacadas o influyentes.
     - Capturar las palabras de contraste como "but" o "however" es eficiente, porque las reseñas que contienen esa palabra son una introducción para después dar la opinión real.
     - La característica 8 sube un poco la corrección final, porque al escribir "must see", por ejemplo, da igual el resto de la reseña, sabemos que va a ser positivo
     
     - A su vez, hemos descartado varias características que reducían la corrección. Por ejemplo, probamos a incluir una característica
       que hiciera un conteo simple de partículas negativas, otra que midiese la longitud de las reseñas (que no funcionó debido a que
       positivas y negativas tienen una longitud media similar en este corpus) y otra que hiciera un conteo de exclamaciones e interrogaciones.
       La característica que medía adjetivos de intensidad también ha sido descartada ya que bajaba la corrección.
       Otra característica descartada es la que capturaba los superlativos de palabras como "best","greatest", puesto que empeoraba los resultados (puede deberse a que esa terminación se usa tanto para referirse a cosas positivas como para cosas negativas).
       A su vez, hemos descartado una característica que incluía léxico de pérdida de tiempo, creemos que se debe a que falta que este léxico aparezca con más frecuencia y porque ya tenemos un lexicón de palabras negativas,
       por lo tanto, creando esta característica lo que sucede es que cuenta dos veces lo mismo.
       Hemos probado a incluir la característica que contara con la última palabra solo si era negativa, pero no funcionó, dejó la corrección tal y como estaba. Probando con la primera palabra baja la corrección un poco, es decir, tampoco funciona.
       

  3. SUGERENCIAS DE MEJORA:
     - Ampliar el lexicón con palabras específicas del dominio del cine ("overacted", "cliché").
     - Probar con n-gramas para comparar expresiones ("one of the best").
     - Buscar números o fracciones ("10/10").
     - En el caso de las reseñas de películas, nos podríamos apoyar en el sistema de puntuación de la web 
     en las que están publicadas (normalmente, estrellas o nota del 1 al 10).
     - Probar con otros clasificadores (Máxima entropía, árboles de decisión) para comparar rendimiento.
     - Eliminar palabras como "the", "is" para que el modelo no se distraiga con palabras que no aportan nada a nuestro clasificador.
      
""")

    print(f'-' * 50)
    print(f'\n## ¡FIN DEL PROGRAMA! ##\n')