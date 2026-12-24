"""Texto, agrupación por hecho, particiones y lectura del conjunto. Todo es inventado."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from claim_extraction.data import (
    event_groups,
    fingerprint,
    fold_split,
    load_development,
    load_test,
    make_partitions,
    near_duplicate_groups,
    validate_reference_table,
)
from claim_extraction.text import claims_to_cell, input_for_model, join_claims, parse_annotated_claims, split_claims


CLAIMS = ["El café reduce el riesgo de cirrosis.", "Dormir poco eleva la presión arterial."]


def test_claims_survive_every_format() -> None:
    assert split_claims(join_claims(CLAIMS)) == CLAIMS
    assert parse_annotated_claims(claims_to_cell(CLAIMS)) == CLAIMS
    assert parse_annotated_claims(json.dumps(CLAIMS)) == CLAIMS
    assert parse_annotated_claims(CLAIMS[0]) == CLAIMS[:1]
    assert parse_annotated_claims("") == parse_annotated_claims("[]") == []


def test_split_claims_tolerates_loose_model_output() -> None:
    assert split_claims(f" || {CLAIMS[0]}||{CLAIMS[1]} | | {CLAIMS[0].upper()} || ") == CLAIMS
    # Un texto entre corchetes que no es JSON se conserva como una afirmación.
    assert parse_annotated_claims("[sic] El café ayuda [según el estudio]") == ["[sic] El café ayuda [según el estudio]"]


def test_model_input_uses_the_source_or_title_and_body() -> None:
    assert input_for_model({"source_text": "Texto", "title": "Título", "body": "Cuerpo"}) == "Texto"
    assert input_for_model({"title": "Título", "body": "Cuerpo"}) == "Título\n\nCuerpo"


def test_near_duplicates_group_transitively_and_ignore_unrelated_news() -> None:
    base = " ".join(f"palabra{index}" for index in range(60))
    variant = base + " final añadido"
    third = variant + " otra coda"
    other = " ".join(f"distinta{index}" for index in range(60))
    groups = near_duplicate_groups(
        [base, variant, third, other], ["uno dos tres", "cuatro cinco seis", "siete ocho nueve", "diez once doce"]
    )
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def _news(record_id: str, title: str, body: str, claim: str, date: str) -> dict[str, object]:
    return {
        "record_id": record_id, "title": title, "body": body, "source_text": f"{title} {body}",
        "reference_claims": [claim], "published_at": date,
    }


def _event_frame() -> pd.DataFrame:
    dengue = "Brote de dengue en Piura suma casos y hospitales saturados"
    return pd.DataFrame([
        _news("a", dengue, "El brote de dengue avanza en la región y preocupa a los médicos.", "Piura registró 300 casos de dengue.", "2026-03-01"),
        _news("b", "Hospitales saturados en Piura por el brote de dengue", "Los hospitales de Piura atienden más casos de dengue.", "El dengue saturó los hospitales de Piura.", "2026-03-03T10:00:00Z"),
        _news("c", dengue, "Los médicos piden camas ante el brote de dengue de este año.", "Piura necesita más camas por el dengue.", "2026-09-20"),
        _news("d", "Caminar media hora mejora el ánimo", "Un ensayo midió el efecto de la caminata diaria.", "Caminar mejora el estado de ánimo.", "2026-03-02"),
        _news("e", "Universidad presenta un estudio sobre pasos diarios", "Participaron oficinistas de tres ciudades.", "CAMINAR mejora el estado de ánimo", "2026-08-02"),
    ])


def test_event_groups_join_the_same_event_and_respect_the_window() -> None:
    a, b, c, d, e = event_groups(_event_frame())
    assert a == b  # mismo hecho contado con otras palabras y dos días de diferencia
    assert c != a  # título igual, pero seis meses después
    assert d == e  # comparten la afirmación, aunque cambien fecha y texto
    assert d != a


def test_event_groups_ignore_the_window_without_a_date_and_accept_manual_links() -> None:
    frame = _event_frame()
    undated = frame.assign(published_at=["2026-03-01", "2026-03-03", "", "2026-03-02", "2026-08-02"])
    assert event_groups(undated)[2] == event_groups(undated)[0]
    linked = event_groups(frame, extra_links=[("a", "d")])
    assert linked[0] == linked[3] == linked[4]
    with pytest.raises(ValueError, match="no están"):
        event_groups(frame, extra_links=[("a", "zzz")])


def test_partitions_never_divide_a_group_and_are_reproducible() -> None:
    groups = [index // 2 if index < 120 else index for index in range(400)]
    counts = [1 + (group * 7) % 4 for group in groups]
    table = make_partitions(groups, counts, seed=1).assign(group=groups, count=counts)
    assert table.groupby("group")[["split", "fold"]].nunique().eq(1).all().all()
    sizes = table["split"].value_counts(normalize=True)
    assert sizes["train"] == pytest.approx(0.8, abs=0.03)
    assert sizes["validation"] == pytest.approx(0.1, abs=0.03)
    assert sizes["test"] == pytest.approx(0.1, abs=0.03)
    assert set(table.loc[table["split"].eq("test"), "fold"]) == {-1}
    folds = table.loc[table["split"].ne("test"), "fold"].value_counts()
    assert set(folds.index) == set(range(5)) and folds.max() - folds.min() <= 6
    pd.testing.assert_frame_equal(make_partitions(groups, counts, seed=1), make_partitions(groups, counts, seed=1))
    assert not make_partitions(groups, counts, seed=1).equals(make_partitions(groups, counts, seed=2))


def test_partitions_reject_tiny_datasets() -> None:
    with pytest.raises(ValueError, match="10 grupos"):
        make_partitions(list(range(9)), [1] * 9, seed=1)


def _write_dataset(directory: Path, rows: int = 60) -> pd.DataFrame:
    frame = pd.DataFrame({
        "record_id": [f"r{index}" for index in range(rows)],
        "source_text": [f"Noticia inventada número {index}." for index in range(rows)],
        "reference_claims": [[f"Afirmación {index} de prueba.", *([f"Otra {index} distinta."] if index % 3 else [])] for index in range(rows)],
        "event_group": [str(index // 2) for index in range(rows)],
    })
    frame[["split", "fold"]] = make_partitions(
        frame["event_group"].astype(int).tolist(), frame["reference_claims"].map(len).tolist(), seed=3
    ).to_numpy()
    fingerprints = {name: fingerprint(part) for name, part in frame.groupby("split")}
    (directory / "split_summary.json").write_text(json.dumps({"folds": 5, "fingerprints": fingerprints}), encoding="utf-8")
    _write_splits(directory, frame)
    return frame


def _write_splits(directory: Path, frame: pd.DataFrame) -> None:
    cells = frame.assign(reference_claims=frame["reference_claims"].map(claims_to_cell))
    for name in ("train", "validation", "test"):
        cells[cells["split"].eq(name)].to_csv(directory / f"{name}.csv", index=False)


def test_dataset_round_trip_and_folds_cover_development_once(tmp_path: Path) -> None:
    frame = _write_dataset(tmp_path)
    development, test = load_development(tmp_path), load_test(tmp_path)
    assert sum(map(len, development.values())) + len(test) == len(frame)
    assert isinstance(development["train"]["reference_claims"].iloc[0], list)
    held_ids: list[str] = []
    for fold in range(5):
        fit, held = fold_split(development, fold)
        assert not set(fit["event_group"]) & set(held["event_group"])
        assert not set(test["record_id"]) & (set(fit["record_id"]) | set(held["record_id"]))
        held_ids += held["record_id"].tolist()
    assert sorted(held_ids) == sorted(pd.concat(development.values())["record_id"])
    with pytest.raises(ValueError, match="no existe"):
        fold_split(development, 5)


def test_development_does_not_open_test(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    (tmp_path / "test.csv").unlink()
    assert set(load_development(tmp_path)) == {"train", "validation"}


def test_loading_rejects_changes_and_leaks(tmp_path: Path) -> None:
    frame = _write_dataset(tmp_path)
    changed = frame.copy()
    row = changed.index[changed["split"].eq("train")][0]
    changed.at[row, "reference_claims"] = ["Una afirmación editada después."]
    _write_splits(tmp_path, changed)
    with pytest.raises(ValueError, match="cambió"):
        load_development(tmp_path)

    # event_group no entra en la huella: la fuga se comprueba aparte.
    leaked = frame.copy()
    leaked.loc[leaked["split"].eq("test"), "event_group"] = leaked.loc[row, "event_group"]
    _write_splits(tmp_path, leaked)
    load_development(tmp_path)
    with pytest.raises(ValueError, match="fuga"):
        load_test(tmp_path)


def test_fingerprint_ignores_row_order_but_not_content() -> None:
    frame = pd.DataFrame({"record_id": ["a", "b"], "source_text": ["x", "y"], "reference_claims": [CLAIMS, CLAIMS[:1]]})
    assert fingerprint(frame) == fingerprint(frame.iloc[::-1])
    assert fingerprint(frame) != fingerprint(frame.assign(source_text=["x", "z"]))


def test_reference_table_rejects_missing_claims_and_duplicates() -> None:
    row = {"record_id": "a", "source_text": "x", "reference_claims": claims_to_cell(CLAIMS)}
    assert validate_reference_table(pd.DataFrame([row]))["reference_claims"].iloc[0] == CLAIMS
    with pytest.raises(ValueError, match="sin afirmaciones"):
        validate_reference_table(pd.DataFrame([{**row, "reference_claims": "[]"}]))
    with pytest.raises(ValueError, match="duplicados"):
        validate_reference_table(pd.DataFrame([row, row]))
