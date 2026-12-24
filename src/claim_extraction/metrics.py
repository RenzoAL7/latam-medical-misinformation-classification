"""Emparejamiento de afirmaciones, métricas con referencia y diagnósticos de las salidas."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import mean
from typing import Any

from .experiment import METRIC_COLUMNS as METRICS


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

def match_claims(
    references: Sequence[str],
    predictions: Sequence[str],
    scorer: Callable[[object, object], float] = meteor,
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


def score_articles(
    rows: Iterable[Mapping[str, Any]],
    *,
    bertscore_scorer: Callable[[list[str], list[str]], list[tuple[float, float, float]]] = bertscore_prf,
    meteor_scorer: Callable[[object, object], float] = meteor,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Calcula las métricas por noticia y devuelve también los pares formados.

    El puntaje de una noticia es la suma de los puntajes de sus pares dividida
    entre la mayor de las dos cantidades (referencias o predicciones). Así cada
    afirmación que falta o sobra cuenta como cero. Con una sola afirmación en
    cada lado, el resultado es el mismo que en Seminario I.
    """
    articles = [dict(row) for row in rows]
    if not articles:
        raise ValueError("No hay noticias para evaluar.")
    pairs: list[dict[str, Any]] = []
    for position, article in enumerate(articles):
        if not article["reference_claims"]:
            raise ValueError(f"La noticia {article['record_id']} no tiene afirmaciones de referencia.")
        for reference_index, claim_index, score in match_claims(
            article["reference_claims"], article["claims"], meteor_scorer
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
                    "meteor": score,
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

    totals: list[dict[str, float]] = [dict.fromkeys(METRICS, 0.0) for _ in articles]
    for pair in pairs:
        for metric in METRICS:
            totals[pair["article"]][metric] += float(pair[metric])
    scored = []
    for article, total in zip(articles, totals, strict=True):
        expected, generated = len(article["reference_claims"]), len(article["claims"])
        scored.append(
            {
                "record_id": article["record_id"],
                "referencias": expected,
                "generadas": generated,
                "faltantes": max(0, expected - generated),
                "sobrantes": max(0, generated - expected),
                **{metric: value / max(expected, generated) for metric, value in total.items()},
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
    summary |= {metric: mean(float(row[metric]) for row in scored) for metric in METRICS}
    for column in ("referencias", "generadas", "faltantes", "sobrantes"):
        summary[column] = sum(int(row[column]) for row in scored)
    return summary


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
