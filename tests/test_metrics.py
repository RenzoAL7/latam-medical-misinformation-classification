"""Emparejamiento, métricas, líneas base y prueba pareada, con textos inventados."""

from __future__ import annotations

import pandas as pd
import pytest

from claim_extraction.baselines import baseline_predictions, compare_paired, first_sentence, holm, paired_loss_interval
from claim_extraction.experiment import CLAIM_METRIC_COLUMNS, METRIC_COLUMNS
from claim_extraction.metrics import (
    claim_count_labels,
    claim_similarity,
    length_labels,
    match_claims,
    mean_and_deviation,
    operational_diagnostics,
    rouge_l_prf,
    score_articles,
    summarize_articles,
)
from claim_extraction.workflow import evaluate_predictions


def overlap(reference: object, prediction: object) -> float:
    """Sustituto de METEOR sin recursos de NLTK: palabras en común."""
    left, right = set(str(reference).lower().split()), set(str(prediction).lower().split())
    return len(left & right) / len(left | right)


def ones(references: list[str], predictions: list[str]) -> list[tuple[float, float, float]]:
    return [(1.0, 1.0, 1.0)] * len(predictions)


def score(references: list[str], claims: list[str], threshold: float | None = None) -> tuple[dict, list]:
    scored, pairs = score_articles(
        [{"record_id": "1", "reference_claims": references, "claims": claims}],
        claim_threshold=threshold, bertscore_scorer=ones, meteor_scorer=overlap,
    )
    return scored[0], pairs


def test_matching_is_one_to_one_and_maximizes_the_total() -> None:
    # Elegir primero el mejor par (0,0) dejaría un total menor que el cruce.
    table = {("r0", "p0"): 0.9, ("r0", "p1"): 0.8, ("r1", "p0"): 0.7, ("r1", "p1"): 0.0}
    pairs = match_claims(["r0", "r1"], ["p0", "p1"], lambda reference, prediction: table[reference, prediction])
    assert pairs == [(0, 1, 0.8), (1, 0, 0.7)]
    assert match_claims(["r0"], []) == []


def test_similarity_averages_meteor_and_rouge_and_decides_the_pairs() -> None:
    # Con METEOR solo ganaría el primer par; ROUGE-L, que mira el orden, cambia la asignación.
    reference, shuffled, ordered = "a b c d", "d c b a", "a b c x"
    assert overlap(reference, shuffled) > overlap(reference, ordered)
    expected = (overlap(reference, ordered) + rouge_l_prf(reference, ordered)[2]) / 2
    assert claim_similarity(reference, ordered, overlap) == pytest.approx(expected)
    result, pairs = score([reference], [shuffled, ordered])
    assert [pair["claim"] for pair in pairs] == [ordered]
    assert pairs[0]["similitud"] == pytest.approx(expected) and pairs[0]["meteor"] == overlap(reference, ordered)
    assert result["similitud"] == pytest.approx(expected / 2)  # se divide entre las dos generadas
    assert result["similitud"] == pytest.approx((result["meteor"] + result["rouge_l_f1"]) / 2)


def test_claim_metrics_need_a_threshold() -> None:
    result, pairs = score(["uno dos"], ["uno dos"])
    assert not set(CLAIM_METRIC_COLUMNS) & set(result) and "acierto" not in pairs[0]
    for invalid in (0, 1.2):
        with pytest.raises(ValueError, match="claim_match_threshold"):
            score(["uno dos"], ["uno dos"], invalid)


@pytest.mark.parametrize(
    ("references", "claims", "expected"),
    [
        (["uno dos", "tres cuatro"], ["uno dos"], (1, 1 / 2, 2 / 3)),
        (["uno dos"], ["uno dos", "cinco seis", "siete ocho"], (1 / 3, 1, 1 / 2)),
        (["uno dos"], ["cinco seis"], (0, 0, 0)),
        (["uno dos"], [], (0, 0, 0)),
    ],
)
def test_claim_precision_recall_and_f1(references, claims, expected) -> None:
    result, _ = score(references, claims, 0.7)
    assert tuple(result[name] for name in CLAIM_METRIC_COLUMNS) == pytest.approx(expected)


def test_a_pair_that_equals_the_threshold_is_a_hit() -> None:
    similarity = score(["la vacuna reduce el riesgo"], ["la vacuna baja el riesgo"])[0]["similitud"]
    assert score(["la vacuna reduce el riesgo"], ["la vacuna baja el riesgo"], round(similarity, 12))[0]["f1_afirmaciones"] == 1
    assert score(["la vacuna reduce el riesgo"], ["la vacuna baja el riesgo"], similarity + 0.01)[0]["f1_afirmaciones"] == 0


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
    scored = score_articles(rows, claim_threshold=0.5, bertscore_scorer=ones, meteor_scorer=overlap)[0]
    assert summarize_articles(scored)["f1_afirmaciones"] == pytest.approx(0.5)


def test_mean_and_deviation_by_group_keep_the_order_of_the_groups() -> None:
    articles = pd.DataFrame({"record_id": list("abcd"), "meteor": [0.2, 0.4, 0.6, 1.0]})
    total = mean_and_deviation(articles).iloc[0]
    assert (total["grupo"], total["noticias"]) == ("Todas", 4)
    assert total["meteor_media"] == pytest.approx(0.55) and total["meteor_de"] == pytest.approx(articles["meteor"].std())
    table = mean_and_deviation(articles, claim_count_labels([5, 1, 1, 3])).set_index("grupo")
    assert table.index.tolist() == ["1", "3 o más"] and table["noticias"].tolist() == [2, 2]
    assert table.loc["3 o más", "meteor_media"] == pytest.approx(0.6)


def test_length_groups_use_the_configured_cutoffs() -> None:
    texts = ["palabra " * count for count in (3, 4, 6, 7)]
    assert list(length_labels(texts, [3, 6])) == [
        "hasta 3 palabras", "4 a 6 palabras", "4 a 6 palabras", "más de 6 palabras",
    ]
    for invalid in ([], [6, 3], [0, 5]):
        with pytest.raises(ValueError, match="cortes"):
            length_labels(texts, invalid)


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
    model = pd.DataFrame({"record_id": ids, "similitud": [0.5 + index / 100 for index in range(30)]})
    worse = pd.DataFrame({"record_id": ids[::-1], "similitud": [0.2] * 30})
    table = compare_paired(model, {"Título": worse, "igual": model}).set_index("frente_a")
    assert table.loc["Título", ["noticias", "gana", "pierde", "empata"]].tolist() == [30, 30, 0, 0]
    assert table.loc["Título", "r"] == 1.0 and table.loc["Título", "p"] < 0.001
    assert table.loc["Título", "p_holm"] == pytest.approx(2 * table.loc["Título", "p"])
    assert table.loc["igual", ["p", "p_holm", "r"]].tolist() == [1.0, 1.0, 0.0]
    for incomplete in (worse.head(3), pd.concat([worse, worse.head(1)])):
        with pytest.raises(ValueError, match="mismas noticias"):
            compare_paired(model, {"Título": incomplete})


@pytest.mark.parametrize("method", ["bootstrap", "t"])
def test_loss_interval_is_paired_and_positive_when_quality_drops(method: str) -> None:
    ids = [str(index) for index in range(40)]
    original = pd.DataFrame({"record_id": ids, "similitud": [index / 40 for index in range(40)]})
    # Entre noticias hay mucha variación, pero cada una pierde entre 0,01 y 0,03.
    worse = original.assign(similitud=[value - 0.01 * (1 + index % 3) for index, value in enumerate(original["similitud"])])
    options = {"seed": 1, "method": method, "resamples": 500}
    result = paired_loss_interval(original, worse.iloc[::-1], **options)
    assert result["perdida"] == pytest.approx(0.01975)
    assert 0.01 < result["ic_inferior"] < result["perdida"] < result["ic_superior"] < 0.03
    assert paired_loss_interval(original, worse, **options) == result
    wider = paired_loss_interval(original, worse, level=0.99, **options)
    assert wider["ic_superior"] - wider["ic_inferior"] > result["ic_superior"] - result["ic_inferior"]
    same = paired_loss_interval(original, original, **options)
    assert same == {"perdida": 0, "ic_inferior": 0, "ic_superior": 0}


def test_loss_interval_rejects_unknown_settings() -> None:
    scores = pd.DataFrame({"record_id": ["a", "b"], "similitud": [0.1, 0.2]})
    with pytest.raises(ValueError, match="Método"):
        paired_loss_interval(scores, scores, seed=1, method="otro")
    with pytest.raises(ValueError, match="nivel"):
        paired_loss_interval(scores, scores, seed=1, level=95)
