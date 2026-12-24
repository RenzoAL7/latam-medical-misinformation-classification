"""Emparejamiento, métricas, líneas base y prueba pareada, con textos inventados."""

from __future__ import annotations

import pandas as pd
import pytest

from claim_extraction.baselines import baseline_predictions, compare_paired, first_sentence, holm
from claim_extraction.experiment import METRIC_COLUMNS
from claim_extraction.metrics import match_claims, operational_diagnostics, rouge_l_prf, score_articles, summarize_articles
from claim_extraction.workflow import evaluate_predictions


def overlap(reference: object, prediction: object) -> float:
    """Sustituto de METEOR sin recursos de NLTK: palabras en común."""
    left, right = set(str(reference).lower().split()), set(str(prediction).lower().split())
    return len(left & right) / len(left | right)


def ones(references: list[str], predictions: list[str]) -> list[tuple[float, float, float]]:
    return [(1.0, 1.0, 1.0)] * len(predictions)


def score(references: list[str], claims: list[str]) -> tuple[dict, list]:
    scored, pairs = score_articles(
        [{"record_id": "1", "reference_claims": references, "claims": claims}], bertscore_scorer=ones, meteor_scorer=overlap
    )
    return scored[0], pairs


def test_matching_is_one_to_one_and_maximizes_the_total() -> None:
    # Elegir primero el mejor par (0,0) dejaría un total menor que el cruce.
    table = {("r0", "p0"): 0.9, ("r0", "p1"): 0.8, ("r1", "p0"): 0.7, ("r1", "p1"): 0.0}
    pairs = match_claims(["r0", "r1"], ["p0", "p1"], lambda reference, prediction: table[reference, prediction])
    assert pairs == [(0, 1, 0.8), (1, 0, 0.7)]
    assert match_claims(["r0"], []) == []


def test_perfect_output_scores_one_in_any_order() -> None:
    claims = ["el café reduce la cirrosis", "dormir poco eleva la presión"]
    result, pairs = score(claims, claims[::-1])
    assert all(result[metric] == pytest.approx(1.0) for metric in METRIC_COLUMNS)
    assert len(pairs) == 2 and all(pair["reference_claim"] == pair["claim"] for pair in pairs)


@pytest.mark.parametrize(
    ("references", "claims", "missing", "extra", "expected"),
    [
        (["uno dos", "tres cuatro"], ["uno dos"], 1, 0, 0.5),
        (["uno dos"], ["uno dos", "cinco seis", "siete ocho"], 0, 2, 1 / 3),
        (["uno dos"], [], 1, 0, 0.0),
    ],
)
def test_missing_and_extra_claims_count_as_zero(references, claims, missing, extra, expected) -> None:
    result, _ = score(references, claims)
    assert (result["faltantes"], result["sobrantes"]) == (missing, extra)
    for metric in ("meteor", "rouge_l_f1", "bertscore_f1"):
        assert result[metric] == pytest.approx(expected)


def test_one_claim_per_side_keeps_the_seminar_one_value() -> None:
    reference, prediction = "la vacuna reduce el riesgo", "la vacuna baja el riesgo"
    result, _ = score([reference], [prediction])
    assert result["meteor"] == overlap(reference, prediction)
    assert result["rouge_l_f1"] == rouge_l_prf(reference, prediction)[2] == pytest.approx(0.8)


def test_summary_averages_articles_and_adds_counts() -> None:
    rows = [
        {"record_id": "1", "reference_claims": ["uno dos"], "claims": ["uno dos"]},
        {"record_id": "2", "reference_claims": ["uno dos", "tres"], "claims": []},
    ]
    summary = summarize_articles(score_articles(rows, bertscore_scorer=ones, meteor_scorer=overlap)[0])
    assert summary["meteor"] == pytest.approx(0.5)
    assert (summary["noticias"], summary["referencias"], summary["generadas"], summary["faltantes"]) == (2, 3, 1, 2)


def test_diagnostics_describe_outputs() -> None:
    result = operational_diagnostics([["una dos tres cuatro cinco", "corta"], ["Una dos tres cuatro cinco."], []])
    assert result["noticias_sin_salida"] == pytest.approx(1 / 3)
    assert result["afirmaciones_por_noticia"] == 1
    assert result["menos_de_5_tokens"] == result["repetidas_entre_noticias"] == pytest.approx(1 / 3)
    assert operational_diagnostics([[]])["tokens_por_afirmacion"] == 0


def _references() -> pd.DataFrame:
    return pd.DataFrame({
        "record_id": ["1", "2"], "source_text": ["fuente uno", "fuente dos"],
        "title": ["Título uno", ""], "body": ["Hola. El café reduce la cirrosis en adultos. Fin.", "Sin punto final"],
        "reference_claims": [["El café reduce la cirrosis en adultos."], ["Otra afirmación de prueba."]],
    })


def test_evaluation_aligns_by_record_id_and_requires_every_article() -> None:
    references = _references()
    predictions = pd.DataFrame({"record_id": ["2", "1"], "claims": [[], references["reference_claims"][0]]})
    summary, articles, pairs = evaluate_predictions(predictions, references, bertscore_scorer=ones, meteor_scorer=overlap)
    assert articles.set_index("record_id")["meteor"].to_dict() == {"1": 1.0, "2": 0.0}
    assert summary["meteor"] == 0.5 and len(pairs) == 1
    with pytest.raises(ValueError, match="no cubren"):
        evaluate_predictions(predictions.head(1), references, bertscore_scorer=ones, meteor_scorer=overlap)
    with pytest.raises(ValueError, match="duplicadas"):
        evaluate_predictions(pd.concat([predictions, predictions]), references, bertscore_scorer=ones, meteor_scorer=overlap)


def test_baselines_copy_the_title_and_the_first_useful_sentence() -> None:
    outputs = baseline_predictions(_references())
    assert outputs["titulo"]["claims"].tolist() == [["Título uno"], []]
    assert outputs["primera_oracion"]["claims"].tolist() == [["El café reduce la cirrosis en adultos."], ["Sin punto final"]]
    assert first_sentence("") == ""


def test_holm_matches_a_known_example() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_paired_comparison_reports_direction_ties_and_adjusted_p() -> None:
    ids = [str(index) for index in range(30)]
    model = pd.DataFrame({"record_id": ids, "meteor": [0.5 + index / 100 for index in range(30)]})
    worse = pd.DataFrame({"record_id": ids[::-1], "meteor": [0.2] * 30})
    table = compare_paired(model, {"titulo": worse, "igual": model}).set_index("linea_base")
    assert table.loc["Título", ["gana", "pierde", "empata"]].tolist() == [30, 0, 0]
    assert table.loc["Título", "r"] == 1.0 and table.loc["Título", "p"] < 0.001
    assert table.loc["Título", "p_holm"] == pytest.approx(2 * table.loc["Título", "p"])
    assert table.loc["igual", ["p", "p_holm", "r"]].tolist() == [1.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="mismas noticias"):
        compare_paired(model, {"titulo": worse.head(3)})
