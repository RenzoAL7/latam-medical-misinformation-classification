"""Líneas base sin entrenamiento y comparación pareada con el modelo elegido."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import pandas as pd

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


def compare_paired(
    model_scores: pd.DataFrame, baseline_scores: Mapping[str, pd.DataFrame], *, metric: str = "meteor"
) -> pd.DataFrame:
    """Wilcoxon de rangos con signo, bilateral, del modelo contra cada línea base.

    Se comparan los puntajes por noticia y se excluyen las diferencias iguales a
    cero. ``r`` es la correlación biserial de rangos.
    """
    from scipy.stats import rankdata, wilcoxon

    reference = model_scores.set_index("record_id")[metric].astype(float)
    rows = []
    for name, scores in baseline_scores.items():
        other = scores.set_index("record_id")[metric].astype(float)
        if set(other.index) != set(reference.index) or len(other) != len(reference):
            raise ValueError(f"{name} no cubre las mismas noticias que el modelo.")
        difference = (reference - other.reindex(reference.index)).round(12)
        nonzero = difference[difference != 0]
        if nonzero.empty:
            p_value, effect = 1.0, 0.0
        else:
            p_value = float(wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided").pvalue)
            ranks = rankdata(nonzero.abs())
            effect = float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())
        rows.append(
            {
                "linea_base": BASELINES.get(name, name),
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
