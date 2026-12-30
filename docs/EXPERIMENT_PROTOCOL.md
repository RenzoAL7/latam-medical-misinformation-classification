# Protocolo del experimento de Seminario II

Versión 2 (borrador), 30/12/2026. Todavía no se ha entrenado ningún modelo con este protocolo. El de
Seminario I está en [`EXPERIMENT_PROTOCOL_SEM1.md`](EXPERIMENT_PROTOCOL_SEM1.md).

## 1. Alcance

Cada modelo recibe el título y el cuerpo de una noticia y escribe **una o más afirmaciones médicas**. Cada
afirmación debe ser declarativa, verificable, comprensible por sí sola y fiel a la noticia. El modelo no
decide si son verdaderas.

El experimento compara cuatro modelos y elige uno para la aplicación web. La aplicación, la traducción, la
búsqueda en PubMed y el ranking de artículos quedan fuera de este repositorio por ahora. La clasificación por
tema fue parte de Seminario I y ya no se usa.

## 2. Datos

1. El notebook 01 conserva las noticias aptas con al menos una afirmación de 5 a 80 palabras.
2. El notebook 02 quita las noticias con texto repetido y las que solo repiten afirmaciones de otra.
3. Agrupa las noticias que cuentan el **mismo hecho** y nunca divide un grupo entre particiones ni entre folds.
4. Aparta para test cerca del 10 % de las noticias, solo de grupos **sin ninguna noticia de Seminario I**, porque
   los resultados de test de esa fase ya se conocen.
5. Reparte las demás en 5 folds. No hay un validation aparte: en cada etapa valida uno de los folds.

Las dos divisiones se equilibran por cantidad de afirmaciones (1, 2, 3 o más).

**Noticias de Seminario I.** Son las 3500 que se anotaron en esa fase, no solo las 1271 finales. Se reconocen por
`record_id` o por texto en `artifacts/01_labelstudio/anotacion_csv/hoja_anotacion_3500.csv`, que es local y no se
sube al repositorio. Si una noticia nueva repite a una vieja, se conserva la vieja. Si un grupo mezcla viejas y
nuevas, no va a test. Si los grupos nuevos no alcanzan, el notebook 02 se detiene e indica cuántas noticias faltan;
no completa test con noticias viejas.

**Regla para agrupar.** Dos noticias se enlazan si cumplen al menos una condición, y los enlaces son
transitivos:

- sus textos o afirmaciones son casi iguales (Jaccard de trigramas o bigramas de palabras ≥ 0,5);
- comparten una afirmación idéntica, sin contar mayúsculas ni puntuación;
- se publicaron con 7 días o menos de diferencia y el coseno TF-IDF de su título, afirmaciones y primeras 80
  palabras del cuerpo es ≥ 0,30;
- una persona agregó el par a mano en `EXTRA_LINKS`.

El umbral de 0,30 se eligió revisando pares de las 1271 noticias de Seminario I. En ese conjunto, la regla
anterior (solo Jaccard) agrupaba 91 noticias y la nueva agrupa 396. Según la regla nueva, 31 de las 127 noticias
de test de Seminario I comparten hecho con alguna de train. Los grupos deben revisarse a mano antes de
entrenar: la regla puede unir hechos distintos o dejar separado uno igual.

Cada partición tiene una huella en `split_summary.json`. Si un CSV cambia después de cerrarse, los notebooks se
detienen.

## 3. Modelos

| Modelo | Checkpoint | Tipo | Ajustes que se prueban | Entorno |
| --- | --- | --- | --- | --- |
| T5-HPLT | `HPLT/hplt_t5_base_3_0_spa_Latn` | encoder-decoder en español | completo y LoRA | `transformers` 4.46.1 |
| T5Gemma 2 270M | `google/t5gemma-2-270m-270m` | encoder-decoder multilingüe | completo y LoRA | `transformers` 5 |
| mBART-50 | `facebook/mbart-large-50` | encoder-decoder multilingüe | completo y LoRA | `transformers` 5 |
| Medical-mT5-large | `HiTZ/Medical-mT5-large` | encoder-decoder multilingüe, de textos médicos | completo y LoRA | `transformers` 5 |

- Los cuatro son encoder-decoder y prueban las mismas combinaciones.
- Todos aprenden a escribir las afirmaciones separadas con `||`, en el orden de la anotación.
- Entrada máxima: 1024 tokens de la noticia. Salida máxima: 256 tokens. Se genera con beam search de 4.
- En GPU se entrena con precisión mixta bf16. No se usa fp16, porque los modelos mT5 suelen dar NaN con ella.
- La revisión de cada checkpoint está fijada en `configs/models.json`. T5-HPLT ejecuta código publicado en su
  propio repositorio, fijado a la misma revisión.

## 4. Grid search

Cada combinación se entrena con cuatro folds y se compara por su menor pérdida en el primero (`fold` 0). La pérdida
se compara solo dentro de cada modelo, porque los tokenizadores son distintos.

| Ajuste | Tasa de aprendizaje | Lote efectivo | Rango de LoRA | Combinaciones |
| --- | --- | --- | --- | ---: |
| Completo | 1e-5, 3e-5, 1e-4 | 4, 8 | — | 6 |
| LoRA | 1e-4, 3e-4, 1e-3 | 8 | 8, 16 (alpha 32, dropout 0,1) | 6 |

Son 12 combinaciones en cada uno de los cuatro modelos: 48 entrenamientos. Todos usan 20 épocas como máximo,
early stopping con paciencia de 3, sin warmup ni weight decay, y la semilla 20261103. La grilla se cambia solo en
`configs/experiment.json`.

El notebook 04 muestra la mejor combinación de cada modelo con cada estrategia (completo y LoRA). A la validación
cruzada pasa una por modelo: la de menor pérdida.

## 5. Validación cruzada y elección del modelo

La mejor combinación de cada modelo se entrena 5 veces, dejando fuera un fold distinto cada vez: 20
entrenamientos. El fold que queda fuera se usa para el early stopping y para medir la calidad.

Se reportan la media y la desviación estándar muestral de todas las métricas de la sección 6. Se elige el modelo
con mayor promedio de METEOR y ROUGE-L F1.

Después, el elegido se compara con los otros tres mediante Wilcoxon de rangos con signo, bilateral y pareado por
noticia, con las predicciones de los 5 folds. Se usa la similitud de la sección 6, corrección de Holm y correlación
biserial de rangos. La prueba describe la diferencia; no cambia la elección.

**Limitación.** El early stopping usa el mismo fold que se evalúa, y el primer fold participó en el grid search. Por
eso los puntajes de validación cruzada pueden ser algo optimistas. La estimación final es la de test.

## 6. Cómo se evalúan varias afirmaciones

1. La **similitud** entre una afirmación generada y una de referencia es el promedio de METEOR y ROUGE-L F1.
2. Se emparejan una a una con la asignación de mayor similitud total (algoritmo húngaro).
3. En cada métrica (similitud, METEOR, ROUGE-L y BERTScore), el puntaje de la noticia es la suma de sus pares
   dividida entre la mayor de las dos cantidades. Las afirmaciones que faltan o sobran cuentan como cero.
4. El puntaje del modelo es la media entre noticias.

Ejemplo: si hay dos afirmaciones de referencia y el modelo escribe solo una, con similitud de 0,8, la noticia
obtiene 0,8 / 2 = 0,4. Con una sola afirmación en cada lado, METEOR, ROUGE-L y BERTScore dan lo mismo que en
Seminario I.

**Precisión, recall y F1 de afirmaciones.** Un par es un acierto si su similitud alcanza el umbral τ. La precisión
divide los aciertos entre las afirmaciones generadas y el recall, entre las de referencia. Se calculan por noticia y
luego se promedian. Si la salida está vacía o no hay aciertos, las tres valen 0. **τ no está definido**
(`claim_match_threshold`): mientras falte, estas tres métricas no se calculan. Debe fijarse antes de ver los
resultados de la validación cruzada. Fijarlo no obliga a repetir entrenamientos.

METEOR usa la configuración de NLTK, cuyo stemmer y WordNet están en inglés, así que no reconoce sinónimos ni
todas las flexiones del español. Las métricas miden parecido con la referencia, no veracidad ni exactitud
clínica.

## 7. Entrenamiento final y test

1. El modelo elegido se vuelve a entrenar con todas las noticias que no son de test, salvo un 10 % que se reserva por
   grupos completos para el early stopping. `final/reserva.csv` guarda qué noticias se reservaron.
2. Se evalúa una sola vez en test. `uso_de_test.json` registra qué modelo se usó. Después solo admite ese modelo y
   sus versiones cuantizadas; con otro modelo, otra combinación u otros datos, el notebook 05 se detiene.
3. Se compara con dos líneas base sin entrenamiento: el título y la primera oración del cuerpo con al menos
   cinco palabras.
4. La comparación usa Wilcoxon de rangos con signo, bilateral, sobre la similitud por noticia, con corrección de
   Holm. Se reporta también la correlación biserial de rangos.
5. Las métricas se reportan como media y desviación estándar entre noticias, para todo test y por grupos: según el
   número de afirmaciones de referencia (1, 2, 3 o más) y según la longitud de la noticia. El desglose por longitud
   se omite mientras sus cortes no estén definidos (`length_cutoffs_words`).

Una corrida que falla por un error técnico se repite con la misma semilla. No se repite por tener un mal
resultado.

## 8. Cuantización

El modelo elegido se cuantiza a 8 y a 4 bits (nf4) con `bitsandbytes`.

1. **Elección.** Las versiones se comparan en la parte reservada, sin usar test. Una persona elige la de la
   aplicación y la escribe en `quantization.app_bits`. El notebook 05 no sigue mientras falte.
2. **Test.** Solo se mide cuánto cambia cada versión frente al original.

Para cada versión se reportan las métricas de la sección 6, el tamaño de los pesos en disco, la memoria máxima y el
tiempo por noticia (mediana y percentil 95). Las noticias se procesan de una en una; no se cuentan la carga del
modelo ni una primera noticia de calentamiento. El original se ejecuta en 32 bits.

La pérdida es la similitud del original menos la de la versión cuantizada. Su intervalo de confianza es pareado por
noticia: por ahora, bootstrap de percentiles al 95 % con 10 000 remuestras; también está disponible el de la t de
Student. H2 pide que el intervalo no llegue a un umbral que sigue sin definirse (`max_similarity_loss`).

**Medición en el equipo de la aplicación.** Los tiempos del notebook son del equipo donde se ejecuta. Para medir en
el de la aplicación se copian `final/best/` y `final/reserva.csv` y se usa
`python -m claim_extraction.performance`. La cuantización se hace en ese mismo equipo, porque la precisión de cálculo
queda guardada con los pesos. Sin GPU, la memoria es la RAM del proceso completo, así que cada versión se mide en un
proceso aparte.

**`bitsandbytes` sin GPU.** Su documentación admite CPU x86 y ARM, tanto a 8 como a 4 bits, y avisa que en ARM los
8 bits pueden no estar optimizados. El 30/12/2026 se probó en una CPU ARM (Apple, 4 hilos) con un mBART-50 recortado
a 2 + 2 capas y pesos al azar:

| Versión | Pesos en disco | Tiempo por noticia |
| --- | ---: | ---: |
| 32 bits | 252 MB | 1,01 s |
| 8 bits | 76 MB | 1,07 s |
| 4 bits (nf4) | 47 MB | 1,02 s |

El tamaño baja, pero el tiempo no. Si el equipo de la aplicación no tiene GPU, es posible que H2 no se cumpla con este
formato, porque también exige que baje el tiempo. Falta medirlo allí con el modelo real. El formato final está por
decidir; el módulo de medición sirve también para otro, como CTranslate2.

## 9. Decisiones por confirmar

Conviene cerrarlas antes de entrenar. Cambiarlas después obliga a repetir corridas o a declarar el cambio.

**Sin valor.** El código no los usa hasta que alguien los fije en `configs/experiment.json`:

| Decisión | Campo | Qué pasa mientras falte |
| --- | --- | --- |
| Umbral τ de acierto, y qué modelo genera los pares que se revisan para fijarlo | `claim_match_threshold` | No hay precisión, recall ni F1 de afirmaciones |
| Cortes de longitud de la noticia | `length_cutoffs_words` | No hay desglose por longitud |
| Versión cuantizada de la aplicación | `quantization.app_bits` | El notebook 05 se detiene antes de cuantizar en test |
| Umbral de pérdida de H2 | `quantization.max_similarity_loss` | El intervalo se reporta sin conclusión |

**Propuesta para la longitud:** cortes en 500 y 1000 palabras. En las 1271 noticias de Seminario I separan tres
grupos que leen cantidades distintas de texto con 1024 tokens (medido con mBART-50, el modelo que más texto lee
de los tres medidos):

| Longitud | Noticias | Entran completas | Texto que entra |
| --- | ---: | ---: | ---: |
| Hasta 500 palabras | 26,7 % | 99,4 % | 99,8 % |
| 501 a 1000 palabras | 50,0 % | 48,3 % | 90,6 % |
| Más de 1000 palabras | 23,3 % | 0 % | 49,2 % |

**Con valor provisional:**

| Decisión | Valor provisional | Dónde se cambia |
| --- | --- | --- |
| Valores de la grilla | Sección 4 | `configs/experiment.json` |
| Fold que valida el grid search | El primero (`grid_validation_fold`: 0) | `configs/experiment.json` |
| Tamaño y origen de test | 10 % (`test_fraction`), solo de grupos sin noticias de Seminario I | `configs/experiment.json` y notebook 02 |
| Criterio para elegir el modelo | Promedio de METEOR y ROUGE-L F1 | `configs/experiment.json` |
| Parte reservada del entrenamiento final | 10 % (`early_stopping_fraction`) | `configs/experiment.json` |
| Versiones cuantizadas | 8 y 4 bits, con `bitsandbytes` | `configs/experiment.json` |
| Repeticiones al medir el tiempo | 3 (`timing_repetitions`) | `configs/experiment.json` |
| Intervalo de la pérdida | Bootstrap pareado, 95 %, 10 000 remuestras (`loss_interval`) | `configs/experiment.json` |
| Precisión del modelo original al comparar | 32 bits | `src/claim_extraction/models.py` |
| Límites de entrada y salida | 1024 y 256 tokens | `configs/models.json` |
| Optimizador | AdamW, el que trae `Trainer` | `src/claim_extraction/workflow.py` |
| Largo de una afirmación | De 5 a 80 palabras | `src/claim_extraction/anotacion_csv.py` |
| Reglas para anotar varias afirmaciones | Borrador de la versión 2 | [`GUIA_ANOTACION.md`](GUIA_ANOTACION.md) |

**Sin implementar:** una tercera línea base que copie varias oraciones y qué hacer con las afirmaciones que quedan
fuera de los 1024 tokens. Las dos siguen por definir.

La entrada es de 1024 tokens porque las afirmaciones pueden estar en cualquier parte de la noticia. Es el máximo
de mBART-50 y se usa el mismo en los cuatro modelos. La tabla compara ese límite con el de Seminario I (512). Se
midió el 24/12/2026 con el título y el cuerpo de las 1271 noticias de Seminario I:

| Modelo | Texto que entra con 512 | Con 1024 | Noticias completas con 512 | Con 1024 |
| --- | ---: | ---: | ---: | ---: |
| T5-HPLT | 27,6 % | 52,7 % | 1,6 % | 19,4 % |
| mBART-50 | 43,5 % | 74,4 % | 10,0 % | 50,7 % |
| Medical-mT5-large | 36,4 % | 65,8 % | 5,7 % | 37,5 % |
| T5Gemma 2 270M | sin medir | sin medir | sin medir | sin medir |

- El tokenizador de T5-HPLT cuenta los espacios como tokens, así que le entra menos texto que a los demás.
- T5Gemma 2 se mide cuando se acepte su licencia. El notebook 04 repite la medición con el conjunto nuevo.
- T5-HPLT se preentrenó con 512 tokens, pero su código admite más: usa posiciones relativas y agrupa en una sola
  todas las distancias desde 406 tokens.
- Medical-mT5-large se preentrenó con secuencias de 1024 tokens.

**Memoria.** Falta medir la memoria y el tiempo con 1024 tokens. El ajuste completo de Medical-mT5-large necesita
cerca de 20 GB solo para los pesos, los gradientes y el optimizador, así que no cabe en una GPU de 12 GB. Se prevé
una GPU de unos 40 GB, por confirmar.

## 10. Reproducibilidad

- Una corrida terminada solo se reutiliza si coinciden modelo, revisión, combinación, semilla, límites y datos.
- El manifiesto de cada corrida guarda esos valores, el dispositivo, la precisión y el tiempo.
- Las noticias, anotaciones, predicciones y pesos quedan en `artifacts/`, fuera de Git.
- Se usa una sola semilla. La validación cruzada mide cuánto cambia el resultado con los datos, no con la semilla.

## 11. Fuentes de los modelos

- https://huggingface.co/HPLT/hplt_t5_base_3_0_spa_Latn
- https://huggingface.co/google/t5gemma-2-270m-270m
- https://huggingface.co/facebook/mbart-large-50
- https://huggingface.co/HiTZ/Medical-mT5-large
