"""Emparejamiento de afirmaciones, métricas con referencia y diagnósticos de las salidas."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import mean
from typing import Any

import pandas as pd

from .data import MAX_CLAIM_STRATUM
from .experiment import CLAIM_METRIC_COLUMNS, METRIC_COLUMNS, SIMILARITY, metric_columns


BERTSCORE_MODEL_TYPE = "xlm-roberta-base"
BERTSCORE_LANGUAGE = "es"
_BERTSCORER: Any | None = None


def tokenize(text: object) -> list[str]:
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)


def normalize_for_match(text: object) -> str:
    return " ".join(tokenize(text))


def lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for token_left in left:
        current = [0]
        for index, token_right in enumerate(right, start=1):
            if token_left == token_right:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l_prf(reference: object, prediction: object) -> tuple[float, float, float]:
    """Devuelve precision, recall y F1 de ROUGE-L para un par de textos."""
    ref_tokens = tokenize(reference)
    pred_tokens = tokenize(prediction)
    if not ref_tokens or not pred_tokens:
        return 0.0, 0.0, 0.0
    common = lcs_length(ref_tokens, pred_tokens)
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    if not precision + recall:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)


def meteor(reference: object, prediction: object) -> float:
    """Calcula METEOR con NLTK; exige wordnet y omw-1.4 instalados."""
    try:
        from nltk.translate.meteor_score import meteor_score
    except ImportError as exc:
        raise RuntimeError("Instala el extra models para calcular METEOR.") from exc

    ref_tokens = tokenize(reference)
    pred_tokens = tokenize(prediction)
    if not ref_tokens or not pred_tokens:
        return 0.0
    try:
        return float(meteor_score([ref_tokens], pred_tokens))
    except LookupError as exc:
        raise RuntimeError(
            "Faltan recursos NLTK. Ejecuta: .venv/bin/python -m nltk.downloader wordnet omw-1.4"
        ) from exc


def _bertscore_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _get_bertscorer() -> Any:
    """Carga una vez el encoder para no recargarlo por cada modelo evaluado."""
    global _BERTSCORER
    if _BERTSCORER is not None:
        return _BERTSCORER
    try:
        from bert_score import BERTScorer
    except ImportError as exc:
        raise RuntimeError("Instala el extra models para calcular BERTScore F1.") from exc
    _BERTSCORER = BERTScorer(
        lang=BERTSCORE_LANGUAGE,
        model_type=BERTSCORE_MODEL_TYPE,
        batch_size=8,
        device=_bertscore_device(),
        rescale_with_baseline=False,
    )
    return _BERTSCORER


def bertscore_prf(
    references: list[str], predictions: list[str]
) -> list[tuple[float, float, float]]:
    """Calcula precision, recall y F1 de BERTScore en lote para español."""
    if len(references) != len(predictions):
        raise ValueError("BERTScore requiere la misma cantidad de referencias y predicciones.")

    scores = [(0.0, 0.0, 0.0)] * len(predictions)
    nonempty = [
        index
        for index, (reference, prediction) in enumerate(zip(references, predictions, strict=True))
        if tokenize(reference) and tokenize(prediction)
    ]
    if not nonempty:
        return scores

    precision, recall, f1 = _get_bertscorer().score(
        cands=[predictions[index] for index in nonempty],
        refs=[references[index] for index in nonempty],
    )
    for index, score_precision, score_recall, score_f1 in zip(
        nonempty, precision, recall, f1, strict=True
    ):
        scores[index] = (float(score_precision), float(score_recall), float(score_f1))
    return scores


def claim_similarity(
    reference: object, prediction: object, meteor_scorer: Callable[[object, object], float] = meteor
) -> float:
    """Similitud entre dos afirmaciones: promedio de METEOR y ROUGE-L F1."""
    return (meteor_scorer(reference, prediction) + rouge_l_prf(reference, prediction)[2]) / 2


def match_claims(
    references: Sequence[str],
    predictions: Sequence[str],
    scorer: Callable[[object, object], float] = claim_similarity,
) -> list[tuple[int, int, float]]:
    """Empareja cada afirmación generada con una de referencia, sin repetir ninguna.

    Busca la asignación uno a uno con mayor puntaje total. Devuelve tuplas
    (índice de referencia, índice de predicción, puntaje).
    """
    if not references or not predictions:
        return []
    from scipy.optimize import linear_sum_assignment

    scores = [[scorer(reference, prediction) for prediction in predictions] for reference in references]
    rows, columns = linear_sum_assignment(scores, maximize=True)
    return [(int(row), int(column), float(scores[row][column])) for row, column in zip(rows, columns, strict=True)]


def claim_prf(hits: int, generated: int, expected: int) -> tuple[float, float, float]:
    """Precisión, recall y F1 de afirmaciones; las tres valen 0 si no hay aciertos."""
    if not hits:
        return 0.0, 0.0, 0.0
    precision, recall = hits / generated, hits / expected
    return precision, recall, 2 * precision * recall / (precision + recall)


def score_articles(
    rows: Iterable[Mapping[str, Any]],
    *,
    claim_threshold: float | None = None,
    bertscore_scorer: Callable[[list[str], list[str]], list[tuple[float, float, float]]] = bertscore_prf,
    meteor_scorer: Callable[[object, object], float] = meteor,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Calcula las métricas por noticia y devuelve también los pares formados.

    El puntaje de una noticia es la suma de los puntajes de sus pares dividida
    entre la mayor de las dos cantidades (referencias o predicciones). Así cada
    afirmación que falta o sobra cuenta como cero. Con una sola afirmación en
    cada lado, METEOR, ROUGE-L y BERTScore dan lo mismo que en Seminario I.

    ``claim_threshold`` es la similitud desde la que un par cuenta como acierto.
    Sin ese valor no se calculan la precisión, el recall ni el F1 de afirmaciones.
    """
    if claim_threshold is not None and not 0 < claim_threshold <= 1:
        raise ValueError("claim_match_threshold debe ser mayor que 0 y no pasar de 1.")
    articles = [dict(row) for row in rows]
    if not articles:
        raise ValueError("No hay noticias para evaluar.")
    pairs: list[dict[str, Any]] = []
    for position, article in enumerate(articles):
        if not article["reference_claims"]:
            raise ValueError(f"La noticia {article['record_id']} no tiene afirmaciones de referencia.")
        for reference_index, claim_index, score in match_claims(
            article["reference_claims"],
            article["claims"],
            lambda reference, prediction: claim_similarity(reference, prediction, meteor_scorer),
        ):
            reference = article["reference_claims"][reference_index]
            prediction = article["claims"][claim_index]
            precision, recall, f1 = rouge_l_prf(reference, prediction)
            pairs.append(
                {
                    "article": position,
                    "record_id": article["record_id"],
                    "reference_claim": reference,
                    "claim": prediction,
                    SIMILARITY: score,
                    "meteor": meteor_scorer(reference, prediction),
                    "rouge_l_precision": precision,
                    "rouge_l_recall": recall,
                    "rouge_l_f1": f1,
                }
            )
    bertscores = (
        bertscore_scorer([pair["reference_claim"] for pair in pairs], [pair["claim"] for pair in pairs]) if pairs else []
    )
    if len(bertscores) != len(pairs):
        raise ValueError("El evaluador BERTScore devolvió una cantidad inválida de resultados.")
    for pair, (precision, recall, f1) in zip(pairs, bertscores, strict=True):
        pair |= {"bertscore_precision": precision, "bertscore_recall": recall, "bertscore_f1": f1}

    totals: list[dict[str, float]] = [dict.fromkeys(METRIC_COLUMNS, 0.0) for _ in articles]
    hits = [0] * len(articles)
    for pair in pairs:
        for metric in METRIC_COLUMNS:
            totals[pair["article"]][metric] += float(pair[metric])
        if claim_threshold is not None:
            # El redondeo evita perder un par que iguala el umbral salvo por el error de coma flotante.
            pair["acierto"] = round(pair[SIMILARITY], 12) >= claim_threshold
            hits[pair["article"]] += pair["acierto"]
    scored = []
    for article, total, correct in zip(articles, totals, hits, strict=True):
        expected, generated = len(article["reference_claims"]), len(article["claims"])
        claim_metrics = (
            {} if claim_threshold is None
            else dict(zip(CLAIM_METRIC_COLUMNS, claim_prf(correct, generated, expected), strict=True))
        )
        scored.append(
            {
                "record_id": article["record_id"],
                "referencias": expected,
                "generadas": generated,
                "faltantes": max(0, expected - generated),
                "sobrantes": max(0, generated - expected),
                **{metric: value / max(expected, generated) for metric, value in total.items()},
                **claim_metrics,
            }
        )
    for pair in pairs:
        del pair["article"]
    return scored, pairs


def summarize_articles(scored: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Promedia las métricas entre noticias y suma las afirmaciones que faltan o sobran."""
    if not scored:
        raise ValueError("No hay noticias para resumir.")
    summary: dict[str, float] = {"noticias": len(scored)}
    summary |= {metric: mean(float(row[metric]) for row in scored) for metric in metric_columns(scored[0])}
    for column in ("referencias", "generadas", "faltantes", "sobrantes"):
        summary[column] = sum(int(row[column]) for row in scored)
    return summary


def mean_and_deviation(articles: pd.DataFrame, by: Sequence[str] | None = None) -> pd.DataFrame:
    """Media y desviación estándar muestral de cada métrica entre noticias.

    ``by`` trae el grupo de cada noticia, en el mismo orden que ``articles``. Sin
    ``by`` se resume el conjunto completo en la fila ``Todas``.
    """
    labels = pd.Series(["Todas"] * len(articles) if by is None else list(by), index=articles.index, dtype=object)
    if by is not None and isinstance(by, pd.Categorical):
        order = [name for name in by.categories if name in set(labels)]
    else:
        order = sorted(set(labels))
    grouped = articles.groupby(labels)
    table = pd.DataFrame({"noticias": grouped.size()})
    for metric in metric_columns(articles):
        table[f"{metric}_media"] = grouped[metric].mean()
        table[f"{metric}_de"] = grouped[metric].std(ddof=1)
    return table.loc[order].rename_axis("grupo").reset_index()


def claim_count_labels(counts: Sequence[int]) -> pd.Categorical:
    """Agrupa noticias por cantidad de afirmaciones de referencia: 1, 2, 3 o más."""
    names = [*(str(number) for number in range(1, MAX_CLAIM_STRATUM)), f"{MAX_CLAIM_STRATUM} o más"]
    return pd.Categorical([names[min(int(count), MAX_CLAIM_STRATUM) - 1] for count in counts], names, ordered=True)


def length_labels(texts: Sequence[str], cutoffs: Sequence[int]) -> pd.Categorical:
    """Agrupa noticias por número de palabras. ``cutoffs`` trae el máximo de cada grupo menos el último."""
    limits = [int(value) for value in cutoffs]
    if not limits or limits[0] < 1 or limits != sorted(set(limits)):
        raise ValueError("Los cortes de longitud deben ser enteros positivos y crecientes.")
    names = [f"hasta {limits[0]} palabras"]
    names += [f"{low + 1} a {high} palabras" for low, high in zip(limits, limits[1:])]
    names.append(f"más de {limits[-1]} palabras")
    words = [len(str(text).split()) for text in texts]
    return pd.Categorical([names[sum(count > limit for limit in limits)] for count in words], names, ordered=True)


def operational_diagnostics(outputs: Sequence[Sequence[str]]) -> dict[str, float]:
    """Describe las salidas sin compararlas con la referencia; no mide su calidad."""
    if not outputs:
        raise ValueError("No hay predicciones para diagnosticar.")
    claims = [claim for output in outputs for claim in output]
    lengths = [len(tokenize(claim)) for claim in claims]
    frequencies = Counter(normalize_for_match(claim) for claim in claims)
    return {
        "noticias_sin_salida": sum(not output for output in outputs) / len(outputs),
        "afirmaciones_por_noticia": len(claims) / len(outputs),
        "menos_de_5_tokens": sum(length < 5 for length in lengths) / len(claims) if claims else 0.0,
        "tokens_por_afirmacion": mean(lengths) if lengths else 0.0,
        "repetidas_entre_noticias": sum(count - 1 for count in frequencies.values()) / len(claims) if claims else 0.0,
    }
