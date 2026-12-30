# Extracción de afirmaciones médicas en noticias en español

Este repositorio entrena y compara modelos que leen una noticia médica de Latinoamérica y escriben **una o más
afirmaciones** declarativas, verificables y comprensibles por sí solas.

Los modelos no deciden si una noticia es verdadera o falsa. Tampoco traducen, buscan evidencia ni ordenan
artículos: esos pasos serán parte de la aplicación web, que todavía no está en este repositorio.

**Estado (30/12/2026).** El código ya sigue el plan de Seminario II, pero aún no hay modelos entrenados con él.
Falta anotar noticias nuevas y con varias afirmaciones, y confirmar las
[decisiones pendientes](docs/EXPERIMENT_PROTOCOL.md#9-decisiones-por-confirmar). Los resultados disponibles son
los de [Seminario I](#resultados-de-seminario-1-claims_1271).

## Flujo de trabajo

Los notebooks se ejecutan en orden:

| Paso | Notebook | Qué hace |
| --- | --- | --- |
| 01 | `01_auditar_export_labelstudio.ipynb` | Revisa el export y separa las noticias aptas con una o más afirmaciones |
| 02 | `02_construir_splits_train_val_test.ipynb` | Agrupa las noticias del mismo hecho, aparta test (10 %, solo noticias nuevas) y reparte las demás en 5 folds |
| 03 | `03_entrenar_modelos.ipynb` | Busca la mejor combinación de cada modelo y hace la validación cruzada |
| 04 | `04_evaluar_y_visualizar_modelos.ipynb` | Reporta media y desviación de las métricas, elige un modelo y lo compara con los otros |
| 05 | `05_modelo_final.ipynb` | Reentrena el elegido, lo evalúa una vez en test, lo compara con líneas base y lo cuantiza a 8 y 4 bits |

El método completo está en el [protocolo](docs/EXPERIMENT_PROTOCOL.md).

## Modelos

| Modelo | Checkpoint | Ajustes que se prueban | Entorno |
| --- | --- | --- | --- |
| T5-HPLT | `HPLT/hplt_t5_base_3_0_spa_Latn` | completo y LoRA | HPLT |
| T5Gemma 2 270M | `google/t5gemma-2-270m-270m` | completo y LoRA | principal |
| mBART-50 | `facebook/mbart-large-50` | completo y LoRA | principal |
| Medical-mT5-large | `HiTZ/Medical-mT5-large` | completo y LoRA | principal |

- [`configs/models.json`](configs/models.json): checkpoints con revisión fija, límites de tokens y capas de LoRA.
- [`configs/experiment.json`](configs/experiment.json): grilla, épocas, paciencia, particiones, semilla, criterio de
  elección y cuantización. Los valores `null` siguen por definir.

El plan completo son 69 entrenamientos: 48 del grid search, 20 de la validación cruzada y 1 final.

El ajuste completo de Medical-mT5-large no cabe en una GPU de 12 GB: necesita cerca de 20 GB solo para los pesos, los
gradientes y el optimizador. Se prevé una GPU de unos 40 GB, por confirmar. El consumo real todavía no se ha medido.

## Preparación

Hacen falta dos entornos porque T5-HPLT pide una versión antigua de `transformers`. Usa Python 3.12 en ambos; el
principal también funciona con versiones más nuevas. En Windows, cambia `.venv/bin/python` por
`.venv\Scripts\python`.

Entorno principal:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m nltk.downloader wordnet omw-1.4
```

Entorno para T5-HPLT:

```bash
python3.12 -m venv .venv-hplt
.venv-hplt/bin/python -m pip install -r requirements-hplt.txt
.venv-hplt/bin/python -m nltk.downloader wordnet omw-1.4
```

En el equipo con la GPU NVIDIA, instala PyTorch con CUDA en cada entorno **antes** de `requirements`. El índice
`cu130` sirve para una RTX 5070; en otra GPU, usa el que corresponda a su driver:

```bash
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
```

T5Gemma 2 exige aceptar su licencia en [su página de Hugging Face](https://huggingface.co/google/t5gemma-2-270m-270m)
e iniciar sesión:

```bash
.venv/bin/hf auth login
```

T5-HPLT ejecuta código publicado en su repositorio de Hugging Face. La revisión está fijada, así que no cambia
sin que alguien modifique `configs/models.json`.

Para comprobar el código sin descargar modelos ni usar noticias reales:

```bash
.venv/bin/python -m pytest -q
```

Algunas pruebas entrenan modelos diminutos con pesos al azar. Las que necesitan la otra versión de `transformers`
se omiten, así que conviene ejecutarlas en los dos entornos.

## 01–02. De la anotación al conjunto cerrado

1. Anota en Label Studio o en una hoja de cálculo, según la [guía de anotación](docs/GUIA_ANOTACION.md).
2. Copia el export CSV a `artifacts/01_labelstudio/exports/`.
3. Comprueba que esté `artifacts/01_labelstudio/anotacion_csv/hoja_anotacion_3500.csv`, la hoja de Seminario I. El
   notebook 02 la usa para que ninguna de esas noticias llegue a test.
4. Ejecuta el notebook 01 y luego el 02. Si no hay suficientes noticias nuevas para test, el 02 se detiene.
5. Revisa `grupos_hechos.csv`. Si dos noticias del mismo hecho quedaron en grupos distintos, agrégalas a
   `EXTRA_LINKS`, borra el conjunto recién creado y repite el notebook 02. Hazlo antes de entrenar.

Si anotas en una hoja, varias afirmaciones van en la misma celda separadas con `||`. Este módulo crea la hoja, la
valida y la convierte al formato del export:

```bash
.venv/bin/python -m claim_extraction.anotacion_csv --help
```

La interfaz de Label Studio para varias afirmaciones está en
[`configs/labelstudio_sem2.xml`](configs/labelstudio_sem2.xml). Es un borrador y todavía no está aplicada.

## 03. Grid search y validación cruzada

Abre el notebook 03 con cada entorno y ejecútalo completo. Cada vez entrena los modelos que ese entorno admite y
deja los demás para el otro. Las corridas se guardan en la misma carpeta.

- Si un entrenamiento falla, el notebook sigue con los demás y lista los fallos al final.
- Al repetirlo solo se entrena lo que falta. Se detiene si una corrida guardada usó otros datos u otra configuración.
- Los pesos del grid search y de los folds se borran al terminar. Quedan las pérdidas, los tiempos y las predicciones.
- Este notebook nunca abre `test.csv`.

## 04–05. Elección y evaluación final

El notebook 04 empareja las afirmaciones generadas con las de referencia por su similitud: el promedio de METEOR y
ROUGE-L F1. Las que faltan o sobran cuentan como cero. Reporta las métricas como media ± desviación estándar de los
5 folds, guarda el modelo elegido en `seleccion.json` y lo compara con los otros tres mediante Wilcoxon.

El notebook 05 se abre con el entorno del modelo elegido y usa test una sola vez. Si después se intenta evaluar
otro modelo, se detiene; solo admite las versiones cuantizadas del mismo. Antes de medirlas en test hay que elegir
la de la aplicación en `quantization.app_bits`.

Para medir tamaño, memoria y tiempo en el equipo de la aplicación, con o sin GPU:

```bash
.venv/bin/python -m claim_extraction.performance --help
```

## Recolección de noticias

A las 08:00 y 20:00 de Lima, un flujo en OCI consulta NewsData, extrae los cuerpos, descarta las repetidas y deja
hasta 50 tareas por corrida en Object Storage. Un timer de la VM las importa a Label Studio. El código está en
[`oci_pipeline/`](oci_pipeline/README.md).

## Estructura del repositorio

```text
configs/                 Modelos, experimento e interfaces de Label Studio
docs/                    Protocolos, guía de anotación y resultados agregados
notebooks/               Flujo de trabajo 01–05
oci_pipeline/            Selección de lotes en OCI e importador a Label Studio
src/claim_extraction/    Código que usan los notebooks
tests/                   Pruebas sin noticias reales ni descargas
artifacts/               Datos, modelos y resultados locales (Git lo ignora)
  01_labelstudio/        Exports y auditoría
  02_conjuntos/          Conjuntos cerrados, por ejemplo sem2_v1
  03_corridas/           Grid search, folds y modelo final
  04_validacion_cruzada/ Métricas por fold, Wilcoxon entre modelos, figuras y modelo elegido
  05_resultados_finales/ Test, desglose, líneas base y cuantización
```

Las noticias, anotaciones, predicciones y pesos nunca se suben a Git. En `docs/results/` solo hay resultados
agregados de corridas anteriores.

# Resultados anteriores

Seminario I extraía **una sola** afirmación central y clasificaba las noticias por tema. Su código está en el
commit `a92d16f` y su método, en el [protocolo de Seminario I](docs/EXPERIMENT_PROTOCOL_SEM1.md). Para abrirlo sin
tocar esta copia:

```bash
git worktree add ../claims-sem1 a92d16f
```

Al revisar esos datos con la regla nueva de agrupación, 31 de las 127 noticias de test comparten hecho con alguna
de train. Los puntajes de Seminario I pueden ser algo optimistas por eso y no se comparan directamente con los de
Seminario II.

## Resultados de Seminario 1: `claims_1271`

Resultados agregados del conjunto final (1017 train / 127 validation / 127
test). Las 16 combinaciones de modelo y variante se entrenaron el 26 y el
27/11/2026, con la semilla 20261103, en una PC con una GPU NVIDIA RTX 5070 de
12 GB, precisión mixta bfloat16 y batch efectivo 8. Las noticias, anotaciones,
predicciones y pesos no se publican; esta sección solo reporta agregados.

### Pérdida de validación por variante

La variante de cada modelo se elige por la menor pérdida de validación (en
negrita); el test no interviene en esa elección. Entre paréntesis, la época con
menor pérdida.

| Modelo | 5 épocas | 10 épocas | 20 épocas | LoRA |
| --- | ---: | ---: | ---: | ---: |
| T5S | 0.934 (5) | 0.810 (10) | **0.795 (9)** | 0.827 (9) |
| BARTO | **0.710 (2)** | 0.720 (2) | 0.723 (2) | 0.741 (7) |
| mBART-50 | 0.722 (3) | 0.731 (2) | 0.716 (2) | **0.658 (5)** |
| uMT5-Base | 1.438 (5) | 0.971 (10) | **0.841 (18)** | 0.910 (8) |

El early stopping (paciencia 3) detuvo BARTO y mBART-50 en la quinta época en
las variantes de 10 y 20 épocas. Las 12 combinaciones de ajuste completo
sumaron 169 minutos de entrenamiento y las 4 de LoRA, 43. LoRA entrenó entre el
0.30 % (uMT5-Base) y el 0.71 % (T5S) de los parámetros.

### Métricas en test

Medias sobre las 127 noticias de test, con la variante elegida de cada modelo.
Las dos líneas base no se entrenan: copian el título o la primera oración del
cuerpo.

| Sistema | Variante | METEOR | ROUGE-L F1 | BERTScore F1 |
| --- | --- | ---: | ---: | ---: |
| mBART-50 | LoRA | **0.528** | **0.517** | **0.926** |
| BARTO | 5 épocas | 0.511 | 0.501 | 0.924 |
| T5S | 20 épocas | 0.466 | 0.467 | 0.918 |
| uMT5-Base | 20 épocas | 0.427 | 0.415 | 0.910 |
| Primera oración | — | 0.280 | 0.220 | 0.856 |
| Título | — | 0.241 | 0.276 | 0.869 |

La desviación estándar de METEOR entre noticias va de 0.27 a 0.29 en los cuatro
modelos, así que la variación entre noticias es mayor que la diferencia entre
modelos.

### Prueba de Wilcoxon (exploratoria)

Wilcoxon de rangos con signo, bilateral, sobre el METEOR por noticia, con
corrección de Holm sobre siete comparaciones. Se decidió después de ver test,
así que se reporta como análisis exploratorio (sección 4.2 del
[protocolo de Seminario I](docs/EXPERIMENT_PROTOCOL_SEM1.md)).
«Gana / pierde / empata» cuenta noticias desde el primer sistema; r es la
correlación biserial de rangos.

| Comparación | Diferencia media | Gana / pierde / empata | r | p ajustado (Holm) |
| --- | ---: | :---: | ---: | ---: |
| mBART-50 vs. primera oración | +0.248 | 94 / 32 / 1 | 0.72 | < 0.001 |
| BARTO vs. primera oración | +0.232 | 95 / 30 / 2 | 0.69 | < 0.001 |
| T5S vs. primera oración | +0.187 | 89 / 38 / 0 | 0.56 | < 0.001 |
| uMT5-Base vs. primera oración | +0.147 | 83 / 44 / 0 | 0.45 | < 0.001 |
| mBART-50 vs. uMT5-Base | +0.101 | 65 / 42 / 20 | 0.36 | 0.004 |
| mBART-50 vs. T5S | +0.062 | 63 / 43 / 21 | 0.28 | 0.022 |
| mBART-50 vs. BARTO | +0.016 | 52 / 50 / 25 | 0.10 | 0.379 |

Los cuatro modelos superan a la primera oración. mBART-50 supera a uMT5-Base y
a T5S, y no difiere significativamente de BARTO.

### Clasificación de temas

Validación cruzada de 5 folds sobre las 1144 noticias de train y validation:

| Representación | Clasificador | F1 macro (media ± DE) | Exactitud media |
| --- | --- | ---: | ---: |
| mpnet multilingüe | SVM lineal | **0.777 ± 0.028** | 0.809 |
| TF-IDF | SVM lineal | 0.771 ± 0.046 | 0.813 |
| mpnet multilingüe | Regresión logística | 0.754 ± 0.020 | 0.799 |
| TF-IDF | Regresión logística | 0.746 ± 0.034 | 0.786 |
| MiniLM multilingüe | SVM lineal | 0.724 ± 0.034 | 0.781 |
| MiniLM multilingüe | Regresión logística | 0.711 ± 0.018 | 0.760 |

La combinación elegida, mpnet con SVM lineal, se evaluó una sola vez en test:
F1 macro de 0.644 y exactitud de 0.756.

| Tema | n en test | F1 |
| --- | ---: | ---: |
| Cáncer | 21 | 0.905 |
| Infecciosas e inmunidad | 30 | 0.885 |
| Nutrición y suplementos | 11 | 0.741 |
| Cardiometabólicas | 20 | 0.727 |
| Salud mental y neurología | 16 | 0.688 |
| Otra | 27 | 0.565 |
| Sistema de salud y políticas | 2 | 0.000 |

Sistema de salud y políticas tiene solo 2 noticias en test, así que su F1 no es
estable.

Estos puntajes miden similitud con la afirmación de referencia y acuerdo con el
tema anotado. No prueban exactitud clínica ni veracidad de las noticias.

## Resultados anteriores: corrida controlada de 400

La corrida histórica `sem1_20261102_400_claims_controlled_5ep_v2` evaluó los
cuatro modelos sobre 40 noticias de prueba, a partir de un conjunto cerrado de
400 noticias (320 de entrenamiento, 40 de validación y 40 de prueba). Todos
usaron hasta cinco épocas, batch efectivo 8, learning rate 3e-5, sin warmup ni
weight decay y cuatro beams; el checkpoint se escogió por pérdida de validación.

| Modelo | METEOR | ROUGE-L F1 | BERTScore F1 |
| --- | ---: | ---: | ---: |
| T5S | 0.1735 | 0.2209 | 0.8246 |
| BARTO | 0.3150 | 0.3258 | 0.8997 |
| mBART-50 | 0.2786 | 0.2941 | 0.8974 |
| uMT5-Base | 0.2160 | 0.1981 | 0.7427 |

En ese piloto BARTO obtuvo el valor más alto en las tres métricas. Los puntajes
miden similitud entre la predicción y la afirmación de referencia: no prueban
veracidad médica ni exactitud clínica. Consulta los
[resultados agregados y sus figuras](docs/results/sem1_20261102_400_claims_controlled_5ep_v2/README.md)
para el detalle. Esta corrida de 400 no se combina ni se compara directamente
con el piloto `claims_500_v1` de 500 claims.
