# Protocolo del experimento de Seminario II

Versión 1 (borrador), 24/12/2026. Todavía no se ha entrenado ningún modelo con este protocolo. El de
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
4. Separa 80 % para train, 10 % para validation y 10 % para test. Estratifica por cantidad de afirmaciones (1, 2,
   3 o más).
5. Asigna 5 folds sobre train y validation juntos.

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

Cada combinación se entrena con train y se compara por su menor pérdida en validation. La pérdida se compara
solo dentro de cada modelo, porque los tokenizadores son distintos.

| Ajuste | Tasa de aprendizaje | Lote efectivo | Rango de LoRA | Combinaciones |
| --- | --- | --- | --- | ---: |
| Completo | 3e-5, 1e-4 | 4, 8 | — | 4 |
| LoRA | 1e-4, 3e-4 | 8 | 8, 16 (alpha 32, dropout 0,1) | 4 |

Son 8 combinaciones en cada uno de los cuatro modelos: 32 entrenamientos. Todos usan 20 épocas como máximo,
early stopping con paciencia de 3, sin warmup ni weight decay, y la semilla 20261103. Los valores están en
`configs/experiment.json`.

## 5. Validación cruzada y elección del modelo

La mejor combinación de cada modelo se entrena 5 veces, dejando fuera un fold distinto cada vez: 20
entrenamientos. El fold que queda fuera se usa para el early stopping y para medir la calidad.

Se reportan la media y la desviación estándar muestral de METEOR, ROUGE-L y BERTScore (precisión, recall y F1).
Se elige el modelo con mayor promedio de METEOR y ROUGE-L F1.

**Limitación.** El early stopping usa el mismo fold que se evalúa, y validation participó en el grid search. Por
eso los puntajes de validación cruzada pueden ser algo optimistas. La estimación final es la de test.

## 6. Cómo se evalúan varias afirmaciones

1. Se calcula METEOR entre cada afirmación generada y cada una de referencia.
2. Se emparejan una a una con la asignación de mayor METEOR total.
3. En cada métrica, el puntaje de la noticia es la suma de sus pares dividida entre la mayor de las dos
   cantidades. Las afirmaciones que faltan o sobran cuentan como cero.
4. El puntaje del modelo es la media entre noticias.

Ejemplo: si hay dos afirmaciones de referencia y el modelo escribe solo una, con METEOR de 0,8, la noticia
obtiene 0,8 / 2 = 0,4. Con una sola afirmación en cada lado, el cálculo es el mismo de Seminario I.

METEOR usa la configuración de NLTK, cuyo stemmer y WordNet están en inglés, así que no reconoce sinónimos ni
todas las flexiones del español. Las métricas miden parecido con la referencia, no veracidad ni exactitud
clínica.

## 7. Test

1. El modelo elegido se vuelve a entrenar con train y early stopping en validation.
2. Se evalúa una sola vez en test. `uso_de_test.json` registra qué modelo se usó y el notebook 05 se detiene si
   después se intenta con otro.
3. Se compara con dos líneas base sin entrenamiento: el título y la primera oración del cuerpo con al menos
   cinco palabras.
4. La comparación usa Wilcoxon de rangos con signo, bilateral, sobre el METEOR por noticia, con corrección de
   Holm. Se reporta también la correlación biserial de rangos.

Una corrida que falla por un error técnico se repite con la misma semilla. No se repite por tener un mal
resultado.

## 8. Cuantización

El modelo elegido se cuantiza a 4 bits (nf4). El notebook 05 compara calidad, memoria y tiempo en validation,
para no volver a usar test.

## 9. Decisiones por confirmar

Conviene cerrarlas antes de entrenar. Cambiarlas después obliga a repetir corridas o a declarar el cambio.

| Decisión | Valor provisional | Dónde se cambia |
| --- | --- | --- |
| Criterio para elegir el modelo | Promedio de METEOR y ROUGE-L F1 | `configs/experiment.json` |
| Valores de la grilla | Sección 4 | `configs/experiment.json` |
| Límites de entrada y salida | 1024 y 256 tokens | `configs/models.json` |
| Emparejamiento | Por METEOR, dividido entre la mayor cantidad | `src/claim_extraction/metrics.py` |
| Datos del entrenamiento final | Solo train, con early stopping en validation | Notebook 05 |
| Reglas para anotar varias afirmaciones | Borrador de la versión 2 | [`GUIA_ANOTACION.md`](GUIA_ANOTACION.md) |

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
