"""Líneas base sin entrenamiento y comparaciones pareadas por noticia."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import pandas as pd

from .experiment import SIMILARITY
from .metrics import tokenize
from .text import clean_text


BASELINES = {"titulo": "Título", "primera_oracion": "Primera oración"}
_MIN_SENTENCE_TOKENS = 5


def first_sentence(body: object) -> str:
    """Primera oración del cuerpo con al menos cinco palabras; si no hay, todo el cuerpo."""
    text = clean_text(body)
    for sentence in re.split(r"(?<=[.!?…])\s+", text):
        if len(tokenize(sentence)) >= _MIN_SENTENCE_TOKENS:
            return sentence
    return text


def baseline_predictions(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Cada línea base propone una sola afirmación por noticia."""
    outputs = {
        "titulo": [clean_text(title) for title in frame["title"]],
        "primera_oracion": [first_sentence(body) for body in frame["body"]],
    }
    return {
        name: pd.DataFrame(
            {"record_id": frame["record_id"].tolist(), "claims": [[claim] if claim else [] for claim in claims]}
        )
        for name, claims in outputs.items()
    }


def holm(p_values: Sequence[float]) -> list[float]:
    """Ajuste de Holm para varias comparaciones."""
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def _paired_differences(left: pd.DataFrame, right: pd.DataFrame, metric: str, name: str) -> pd.Series:
    """Puntaje de ``left`` menos el de ``right`` en cada noticia."""
    first, second = (scores.set_index("record_id")[metric].astype(float) for scores in (left, right))
    if set(first.index) != set(second.index) or not len(first) == len(second) == first.index.nunique():
        raise ValueError(f"{name} no cubre las mismas noticias, una vez cada una.")
    return (first - second.reindex(first.index)).round(12)


def compare_paired(
    chosen: pd.DataFrame, others: Mapping[str, pd.DataFrame], *, metric: str = SIMILARITY
) -> pd.DataFrame:
    """Wilcoxon de rangos con signo, bilateral, del modelo elegido contra cada uno de los demás.

    ``others`` va del nombre de cada sistema a sus puntajes por noticia. Se
    excluyen las diferencias iguales a cero. ``r`` es la correlación biserial de
    rangos: positiva si gana el elegido. ``p_holm`` ajusta por el número de
    comparaciones de la tabla.
    """
    from scipy.stats import rankdata, wilcoxon

    rows = []
    for name, scores in others.items():
        difference = _paired_differences(chosen, scores, metric, name)
        nonzero = difference[difference != 0]
        if nonzero.empty:
            p_value, effect = 1.0, 0.0
        else:
            p_value = float(wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided").pvalue)
            ranks = rankdata(nonzero.abs())
            effect = float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())
        rows.append(
            {
                "frente_a": name,
                "noticias": len(difference),
                "diferencia_media": float(difference.mean()),
                "gana": int((difference > 0).sum()),
                "pierde": int((difference < 0).sum()),
                "empata": int((difference == 0).sum()),
                "r": effect,
                "p": p_value,
            }
        )
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"].tolist())
    return table


def paired_loss_interval(
    original: pd.DataFrame,
    changed: pd.DataFrame,
    *,
    seed: int,
    metric: str = SIMILARITY,
    method: str = "bootstrap",
    level: float = 0.95,
    resamples: int = 10_000,
) -> dict[str, float]:
    """Intervalo de confianza de lo que pierde un modelo al cuantizarlo, pareado por noticia.

    La pérdida es el puntaje del original menos el del cuantizado: es positiva si
    cuantizar empeora. ``bootstrap`` remuestrea noticias y toma percentiles; ``t``
    usa la distribución t de Student.
    """
    import numpy as np
    from scipy.stats import t

    if not 0 < level < 1:
        raise ValueError("El nivel de confianza debe estar entre 0 y 1.")
    difference = _paired_differences(original, changed, metric, "La versión cuantizada").to_numpy()
    if len(difference) < 2:
        raise ValueError("Se necesitan al menos dos noticias para el intervalo.")
    center, tail = float(difference.mean()), (1 - level) / 2
    if method == "bootstrap":
        generator = np.random.default_rng(seed)
        means = [generator.choice(difference, len(difference)).mean() for _ in range(int(resamples))]
        lower, upper = np.quantile(means, [tail, 1 - tail])
    elif method == "t":
        margin = t.ppf(1 - tail, len(difference) - 1) * difference.std(ddof=1) / np.sqrt(len(difference))
        lower, upper = center - margin, center + margin
    else:
        raise ValueError(f"Método de intervalo desconocido: {method}. Usa bootstrap o t.")
    return {"perdida": center, "ic_inferior": float(lower), "ic_superior": float(upper)}
