"""Lectura, agrupación y partición de tablas locales no versionadas."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .text import claim_key, claims_to_cell, clean_text, parse_annotated_claims


REQUIRED_REFERENCE_COLUMNS = {"record_id", "source_text", "reference_claims"}
DEVELOPMENT_SPLITS = ("train", "validation")
SPLITS = (*DEVELOPMENT_SPLITS, "test")
# Calibrados con las 1271 noticias de Seminario I: desde 0,30 casi todos los pares revisados
# hablan del mismo hecho; por debajo aparecen noticias que solo comparten enfermedad.
EVENT_THRESHOLD = 0.30
EVENT_WINDOW_DAYS = 7
_EVENT_BODY_WORDS = 80


def read_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(path), dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _shingles(text: str, size: int) -> set[str]:
    words = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[index : index + size]) for index in range(len(words) - size + 1)}


def _similar(left: set[str], right: set[str], threshold: float) -> bool:
    # Si los tamaños ya impiden alcanzar el umbral, se evita calcular la intersección.
    if not left or not right or min(len(left), len(right)) < threshold * max(len(left), len(right)):
        return False
    common = len(left & right)
    return common / (len(left) + len(right) - common) >= threshold


class _Groups:
    """Unión de conjuntos: cada fila termina con el índice menor de su grupo."""

    def __init__(self, size: int) -> None:
        self.parents = list(range(size))

    def find(self, index: int) -> int:
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def link(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        self.parents[max(root_left, root_right)] = min(root_left, root_right)

    def labels(self) -> list[int]:
        return [self.find(index) for index in range(len(self.parents))]


def near_duplicate_groups(
    sources: Sequence[str],
    claims: Sequence[str],
    *,
    source_threshold: float = 0.5,
    claim_threshold: float = 0.5,
) -> list[int]:
    """Devuelve un grupo por fila; las casi-duplicadas comparten grupo.

    Dos noticias se enlazan si sus textos comparten trigramas de palabras o sus
    claims comparten bigramas (Jaccard mayor o igual al umbral). Captura notas
    de agencia reproducidas con cambios menores, que el hash exacto no detecta.
    """
    if len(sources) != len(claims):
        raise ValueError("sources y claims deben tener la misma longitud.")
    source_sets = [_shingles(text, 3) for text in sources]
    claim_sets = [_shingles(text, 2) for text in claims]
    groups = _Groups(len(sources))
    for left in range(len(sources)):
        for right in range(left + 1, len(sources)):
            if _similar(source_sets[left], source_sets[right], source_threshold) or _similar(
                claim_sets[left], claim_sets[right], claim_threshold
            ):
                groups.link(left, right)
    return groups.labels()


def _similar_event_pairs(texts: Sequence[str], threshold: float) -> Iterable[tuple[int, int]]:
    """Pares cuyo coseno TF-IDF alcanza el umbral."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    # Con pocas noticias no hay frecuencias estables que recortar.
    limits = {"min_df": 2, "max_df": 0.2} if len(texts) >= 50 else {}
    vectors = TfidfVectorizer(
        strip_accents="unicode", sublinear_tf=True, ngram_range=(1, 2), **limits
    ).fit_transform(texts)
    similarity = (vectors @ vectors.T).tocoo()
    for left, right, value in zip(similarity.row, similarity.col, similarity.data, strict=True):
        if left < right and value >= threshold:
            yield int(left), int(right)


def event_groups(
    frame: pd.DataFrame,
    *,
    threshold: float = EVENT_THRESHOLD,
    window_days: int = EVENT_WINDOW_DAYS,
    extra_links: Iterable[tuple[str, str]] = (),
) -> list[int]:
    """Agrupa las noticias que cuentan el mismo hecho.

    Enlaza dos noticias si son casi-duplicadas, si comparten una afirmación
    idéntica o si se publicaron con pocos días de diferencia y se parecen en
    título, afirmaciones y comienzo del cuerpo. Los enlaces son transitivos. Si
    falta una fecha, la ventana no se aplica: es preferible agrupar de más a
    dejar el mismo hecho en dos particiones. ``extra_links`` agrega los pares de
    ``record_id`` que una revisión manual encuentre.
    """
    rows = frame.reset_index(drop=True)
    if rows.empty:
        return []
    claims = [parse_annotated_claims(value) for value in rows["reference_claims"]]
    groups = _Groups(len(rows))
    for index, group in enumerate(
        near_duplicate_groups(rows["source_text"].tolist(), [" ".join(items) for items in claims])
    ):
        groups.link(index, group)

    first_with_claim: dict[str, int] = {}
    for index, items in enumerate(claims):
        for claim in items:
            groups.link(index, first_with_claim.setdefault(claim_key(claim), index))

    published = rows["published_at"] if "published_at" in rows else pd.Series([""] * len(rows))
    dates = pd.to_datetime(published, errors="coerce", utc=True, format="mixed")
    # El título va dos veces para que pese más que el cuerpo.
    texts = [
        " ".join((clean_text(title), clean_text(title), " ".join(items), *clean_text(body).split()[:_EVENT_BODY_WORDS]))
        for title, body, items in zip(rows["title"], rows["body"], claims, strict=True)
    ]
    window = pd.Timedelta(days=window_days)
    for left, right in _similar_event_pairs(texts, threshold):
        if pd.isna(dates[left]) or pd.isna(dates[right]) or abs(dates[left] - dates[right]) <= window:
            groups.link(left, right)

    position = {record_id: index for index, record_id in enumerate(rows["record_id"])}
    for left_id, right_id in extra_links:
        missing = [item for item in (left_id, right_id) if item not in position]
        if missing:
            raise ValueError(f"extra_links nombra record_id que no están en el conjunto: {', '.join(missing)}.")
        groups.link(position[left_id], position[right_id])
    return groups.labels()


def make_partitions(
    groups: Sequence[int], claim_counts: Sequence[int], *, seed: int, folds: int = 5
) -> pd.DataFrame:
    """Reparte en train, validation y test (80/10/10) y asigna los folds de validación cruzada.

    Un grupo nunca se divide, así que los tamaños son aproximados. Se estratifica
    por cantidad de afirmaciones (1, 2, 3 o más) para que las tres particiones
    tengan una mezcla parecida. ``fold`` va de 0 a ``folds - 1`` en train y
    validation, y vale -1 en test, que no participa en la validación cruzada.
    """
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    if len(groups) != len(claim_counts):
        raise ValueError("groups y claim_counts deben tener la misma longitud.")
    if len(set(groups)) < 10:
        raise ValueError("Se necesitan al menos 10 grupos de noticias para separar 80/10/10.")
    groups_array = np.asarray(groups)
    strata = np.minimum(np.asarray(claim_counts), 3)

    tenths = [
        held for _, held in StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed).split(
            np.zeros(len(groups_array)), strata, groups_array
        )
    ]
    split = np.full(len(groups_array), "train", dtype=object)
    split[tenths[0]] = "test"
    split[tenths[1]] = "validation"

    fold = np.full(len(groups_array), -1)
    development = np.flatnonzero(split != "test")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for number, (_, held) in enumerate(
        splitter.split(np.zeros(len(development)), strata[development], groups_array[development])
    ):
        fold[development[held]] = number
    return pd.DataFrame({"split": split, "fold": fold})


def _require_columns(frame: pd.DataFrame, expected: set[str], label: str) -> None:
    missing = sorted(expected.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} no contiene las columnas requeridas: {', '.join(missing)}")


def validate_reference_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Valida una tabla de referencias y deja ``reference_claims`` como lista de textos."""
    _require_columns(frame, REQUIRED_REFERENCE_COLUMNS, "El conjunto de referencia")
    work = frame.copy()
    work["source_text"] = work["source_text"].map(clean_text)
    work["reference_claims"] = pd.Series(
        [parse_annotated_claims(value) for value in work["reference_claims"]], index=work.index, dtype=object
    )
    if work["source_text"].eq("").any():
        raise ValueError("El conjunto de referencia contiene source_text vacío.")
    if work["reference_claims"].map(len).eq(0).any():
        raise ValueError("El conjunto de referencia contiene noticias sin afirmaciones.")
    if work["record_id"].duplicated().any():
        raise ValueError("El conjunto de referencia contiene record_id duplicados.")
    return work


def fingerprint(frame: pd.DataFrame) -> str:
    """Resume noticias y afirmaciones de una tabla, sin importar el orden de las filas."""
    lines = sorted(
        "\x1f".join((str(row["record_id"]), clean_text(row["source_text"]), claims_to_cell(parse_annotated_claims(row["reference_claims"]))))
        for row in frame[["record_id", "source_text", "reference_claims"]].to_dict(orient="records")
    )
    return hashlib.sha256("\x1e".join(lines).encode("utf-8")).hexdigest()[:16]


def _summary(directory: Path) -> Mapping[str, Any]:
    path = directory / "split_summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Falta {path}. Ejecuta antes el notebook 02.")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_split(directory: Path, name: str, summary: Mapping[str, Any]) -> pd.DataFrame:
    frame = validate_reference_table(read_table(directory / f"{name}.csv"))
    _require_columns(frame, {"event_group", "fold"}, name)
    if frame["event_group"].map(clean_text).eq("").any():
        raise ValueError(f"{name} tiene noticias sin event_group.")
    frame["fold"] = frame["fold"].astype(int)
    if fingerprint(frame) != summary["fingerprints"][name]:
        raise ValueError(f"{name}.csv cambió después de cerrar el conjunto en el notebook 02.")
    return frame


def load_development(directory: str | Path) -> dict[str, pd.DataFrame]:
    """Lee train y validation. No abre ``test.csv``."""
    root = Path(directory).expanduser()
    summary = _summary(root)
    frames = {name: _load_split(root, name, summary) for name in DEVELOPMENT_SPLITS}
    train, validation = (frames[name] for name in DEVELOPMENT_SPLITS)
    if set(train["event_group"]) & set(validation["event_group"]):
        raise ValueError("Hay fuga entre train y validation: comparten noticias del mismo hecho.")
    pool = pd.concat([train, validation], ignore_index=True)
    if pool["record_id"].duplicated().any():
        raise ValueError("Hay fuga entre train y validation en record_id.")
    if set(pool["fold"]) != set(range(int(summary["folds"]))):
        raise ValueError("Los folds de train y validation no coinciden con split_summary.json.")
    if pool.groupby("event_group")["fold"].nunique().gt(1).any():
        raise ValueError("Un mismo hecho quedó repartido entre dos folds.")
    return frames


def load_test(directory: str | Path) -> pd.DataFrame:
    """Lee ``test.csv`` y comprueba que no comparta hechos con train ni validation."""
    root = Path(directory).expanduser()
    test = _load_split(root, "test", _summary(root))
    for name, frame in load_development(root).items():
        for column in ("record_id", "event_group"):
            if set(test[column]) & set(frame[column]):
                raise ValueError(f"Hay fuga entre {name} y test en {column}.")
    return test


def fold_split(development: Mapping[str, pd.DataFrame], fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve entrenamiento y validación de un fold, sobre train y validation juntos."""
    pool = pd.concat([development[name] for name in DEVELOPMENT_SPLITS], ignore_index=True)
    held = pool["fold"].eq(fold)
    if not held.any() or held.all():
        raise ValueError(f"El fold {fold} no existe.")
    return pool[~held].reset_index(drop=True), pool[held].reset_index(drop=True)
