# Clasificador de opinión de reseñas de cine en inglés

Clasificador lineal de opinión (Naive Bayes) que determina si una reseña de cine en inglés expresa una opinión **positiva** o **negativa**, a partir de características extraídas con un lexicón de opinión.

Trabajo realizado por **Lucas Arroyo Candal** y **Ana Sánchez** para la asignatura de Procesamiento de Lenguaje Natural (Grado en Lingüística y Lenguas Aplicadas, UCM). Mayo de 2026.

---

## Resultados

Evaluación sobre el subcorpus de testeo (2.571 reseñas no vistas durante el entrenamiento):

|Métrica|Valor|
|-|-|
|Corrección (*accuracy*)|**85,10 %**|
|Corrección en desarrollo|82,78 %|

|Clase|Precisión|Cobertura|F1|
|-|-|-|-|
|Positiva|0,8231|0,8876|0,8541|
|Negativa|0,8825|0,8157|0,8478|

**Matriz de confusión** (filas = referencia, columnas = predicción):

||negativa|positiva|
|-|-|-|
|**negativa**|1067|241|
|**positiva**|142|1121|

El modelo es ligeramente más conservador con la clase positiva: tiene mayor precisión al predecir "negativa" (0,88) pero mayor cobertura al predecir "positiva" (0,89). Es decir, falla más por marcar como positivas reseñas que no lo son (241 casos) que al revés (142).

Tiempo total de ejecución: ~9 s (extracción de características: 5,6 s; entrenamiento: 1 s).

---

## Datos

|Archivo|Contenido|
|-|-|
|`Opiniones_positivas.txt`|12.834 reseñas positivas, una por línea|
|`Opiniones_negativas.txt`|12.873 reseñas negativas, una por línea|
|`positivos.json`|2.006 palabras positivas del lexicón de opinión|
|`negativos.json`|4.783 palabras negativas del lexicón de opinión|

Corpus total: **25.707 reseñas**, mezcladas con semilla fija (`random.seed(42)`) y divididas en 75 % entrenamiento (19.280), 15 % prueba/desarrollo (3.856) y 10 % testeo (2.571).

Los archivos completos de reseñas (unos 31 MB) **no se incluyen en este repositorio** por su tamaño y porque no son de elaboración propia. En su lugar se incluye una muestra aleatoria de 300 reseñas por clase, con semilla fija:

|Archivo de muestra|Contenido|
|-|-|
|`Opiniones_positivas_muestra.txt`|300 reseñas positivas (~380 KB)|
|`Opiniones_negativas_muestra.txt`|300 reseñas negativas (~365 KB)|

La muestra permite ejecutar el programa recién clonado el repositorio, sin descargar nada. Las métricas que produce son más bajas e inestables que las de la tabla de resultados —con 450 reseñas de entrenamiento, la corrección ronda el 70-77 % y varía bastante—, porque Naive Bayes necesita volumen para estimar bien las probabilidades. Las cifras de la sección *Resultados* corresponden al corpus completo.

---

## Características

El extractor construye un vector de características por reseña. Se probaron ocho:

1. **Conteo de palabras positivas** presentes en el lexicón.
2. **Conteo de palabras negativas** presentes en el lexicón.
3. **Presencia de palabra concreta** del lexicón (`contiene(masterpiece)`), que permite al modelo aprender qué términos son más discriminantes.
4. **Bigramas significativos**, con listas cerradas de bigramas típicamente positivos (`highly recommended`, `a masterpiece`) y negativos (`worst movie`, `waste of`).
5. **Negación + palabra del lexicón**, para capturar inversiones de polaridad (`not good` → negativo, `not bad` → positivo).
6. **Primera y última palabra** de la reseña.
7. **Presencia de marcadores de contraste** (`but`, `however`, `although`, `yet`).
8. **Fórmulas de recomendación** (`must see`, `highly recommend`, `worth watching`).

### Características más informativas

```
      bigramas_negativos = 2              negati : positi =  68.3 : 1.0
           ultima(8/10")  = True          positi : negati =  53.6 : 1.0
    bigrama(worst_films)  = True          negati : positi =  51.1 : 1.0
      contiene(superbly)  = True          positi : negati =  40.3 : 1.0
     bigrama(worst_film)  = True          negati : positi =  39.6 : 1.0
       bigrama(avoid_at)  = True          negati : positi =  32.4 : 1.0
     negacion+neg(waste)  = True          negati : positi =  24.2 : 1.0
```

Dos observaciones interesantes:

* Los **bigramas superan a las palabras sueltas**: `worst movie` discrimina mejor que `worst` por sí solo, y la acumulación de dos bigramas negativos en una misma reseña es la característica más informativa de todas (68:1).
* La característica de última palabra capta un patrón que no estaba previsto: las reseñas que **terminan con una puntuación numérica** (`8/10`, `9/10`) son fortísimos indicadores de polaridad positiva (53:1 y 29:1). Es un artefacto del género, no del léxico evaluativo.

### Características descartadas

Durante la fase de ajuste se probaron y eliminaron por bajar la corrección:

* Conteo simple de partículas negativas.
* Longitud de la reseña (positivas y negativas tienen longitud media similar en este corpus).
* Conteo de signos de exclamación e interrogación.
* Adjetivos de intensidad.
* Superlativos (`best`, `greatest`): la terminación aparece tanto en contextos positivos como negativos.
* Léxico de "pérdida de tiempo": redundante con el lexicón negativo, contaba dos veces lo mismo.
* Última palabra solo si es negativa (sin efecto) y primera palabra aislada (ligero empeoramiento).

---

## Análisis de errores

De los 664 errores sobre el subcorpus de prueba (3.856 reseñas), los patrones recurrentes son:

* **Opiniones mixtas**: *"Great acting but terrible script"*. El clasificador suma evidencia de ambos signos y la polaridad global se diluye. Los marcadores de contraste ayudan a detectar estas reseñas, pero no a resolverlas.
* **Sarcasmo e ironía**: *"Everyone should totally see this movie! It's frea..."*, etiquetada como positiva y predicha como negativa. El léxico positivo se usa con intención opuesta y el modelo, que es de bolsa de palabras, no tiene forma de acceder a esa inversión pragmática.
* **Reseñas cortas**, con muy pocas palabras del lexicón y por tanto un vector de características casi vacío.
* **Palabras ambiguas** fuera de contexto cinematográfico.

El límite de fondo es el mismo en todos los casos: un modelo lineal sobre un lexicón genérico captura polaridad léxica, no estructura argumentativa ni intención del hablante.

---

## Posibles mejoras

* Ampliar el lexicón con vocabulario propio del dominio (`overacted`, `cliché`).
* Extraer n-gramas de forma automática en lugar de con listas cerradas.
* Detectar puntuaciones numéricas explícitamente (`10/10`), ya que el modelo las está encontrando por accidente a través de la última palabra.
* Eliminar palabras funcionales (`the`, `is`) del espacio de características.
* Comparar con otros clasificadores (máxima entropía, árboles de decisión).

---

## Uso

Requisitos: Python 3 y NLTK.

```bash
pip install nltk
```

### Con la muestra incluida

Renombra los archivos de muestra y ejecuta:

```bash
cp Opiniones_positivas_muestra.txt Opiniones_positivas.txt
cp Opiniones_negativas_muestra.txt Opiniones_negativas.txt
python3 Clasificador_Opinion_Ana_Sanchez_Lucas_Arroyo.py
```

Tarda menos de un segundo. Sirve para comprobar que todo funciona y para leer la salida completa del programa, pero las métricas no son las de la tabla de resultados (ver *Datos*).

### Con el corpus completo

Coloca `Opiniones_positivas.txt` y `Opiniones_negativas.txt` completos en la misma carpeta que el script, con una reseña por línea, y ejecútalo igual. Tarda unos 9 segundos.

El script recorre las cinco fases (datos, características, entrenamiento, análisis y evaluación) e imprime por consola las métricas, la matriz de confusión, los primeros errores y las características más informativas.

---

## Fuentes y atribución

El lexicón de opinión (`positivos.json`, `negativos.json`) no es de elaboración propia: corresponde al Opinion Lexicon de Hu y Liu, compuesto por 2.006 términos positivos y 4.783 negativos.

> Hu, M. y Liu, B. (2004). "Mining and Summarizing Customer Reviews". *Proceedings of the 10th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD-04)*, Seattle, pp. 168–177.

Disponible también en NLTK como `nltk.corpus.opinion_lexicon`.

El corpus de reseñas tampoco es de elaboración propia. *[Pendiente de confirmar la fuente.]*

El código del clasificador, la ingeniería de características y el análisis sí son originales de los autores.

