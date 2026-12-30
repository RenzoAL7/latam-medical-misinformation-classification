"""Lectura, agrupación y partición de tablas locales no versionadas."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .text import build_source_text, claim_key, claims_to_cell, clean_text, parse_annotated_claims


REQUIRED_REFERENCE_COLUMNS = {"record_id", "source_text", "reference_claims"}
SPLITS = ("development", "test")
MAX_CLAIM_STRATUM = 3  # las particiones se equilibran por noticias con 1, 2 y 3 o más afirmaciones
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


def first_phase_mask(frame: pd.DataFrame, first_phase: pd.DataFrame) -> pd.Series:
    """Marca las noticias que ya estaban en Seminario I, por ``record_id`` o por texto.

    El texto se compara porque la misma noticia puede volver a recolectarse con
    otro identificador.
    """
    _require_columns(first_phase, {"record_id", "title", "body"}, "La lista de Seminario I")
    known_ids = set(first_phase["record_id"])
    known_texts = {build_source_text(*pair) for pair in zip(first_phase["title"], first_phase["body"], strict=True)}
    texts = pd.Series(
        [build_source_text(*pair) for pair in zip(frame["title"], frame["body"], strict=True)], index=frame.index
    )
    mask = frame["record_id"].isin(known_ids) | texts.isin(known_texts)
    if not mask.any():
        raise ValueError(
            "Ninguna noticia coincide con la lista de Seminario I. Revisa que sea la lista correcta: "
            "sin ella, test podría incluir noticias cuyos resultados ya se conocen."
        )
    return mask


def _claim_strata(claim_counts: Sequence[int]) -> Any:
    import numpy as np

    return np.minimum(np.asarray(claim_counts, dtype=int), MAX_CLAIM_STRATUM)


def _hold_out(
    groups: Sequence[Any], claim_counts: Sequence[int], *, fraction: float, seed: int, eligible: Sequence[bool] | None = None
) -> tuple[Any, pd.DataFrame]:
    """Aparta grupos completos hasta reunir ``fraction`` de las noticias de cada estrato.

    Recorre los grupos en un orden fijado por la semilla y toma los que no alejan
    la selección de la meta. Se admite el empate para no descartar un grupo que
    completa un estrato aunque pase por una noticia la meta de otro. Devuelve la
    selección y, por estrato, la meta, lo disponible y lo reunido.
    """
    import numpy as np

    if not 0 < fraction < 1:
        raise ValueError("La fracción que se aparta debe estar entre 0 y 1.")
    names = pd.Index(groups).unique()
    codes = names.get_indexer(groups)
    strata = _claim_strata(claim_counts) - 1
    counts = np.zeros((len(names), MAX_CLAIM_STRATUM), dtype=int)
    np.add.at(counts, (codes, strata), 1)
    allowed = np.ones(len(names), dtype=bool)
    if eligible is not None:
        # Basta una noticia no elegible para excluir a todo su grupo.
        allowed[codes[~np.asarray(eligible, dtype=bool)]] = False

    goal = fraction * counts.sum(axis=0)
    taken, chosen = np.zeros(MAX_CLAIM_STRATUM), np.zeros(len(names), dtype=bool)
    for group in np.random.default_rng(seed).permutation(np.flatnonzero(allowed)):
        if np.abs(goal - taken - counts[group]).sum() <= np.abs(goal - taken).sum():
            taken += counts[group]
            chosen[group] = True
    balance = pd.DataFrame(
        {"meta": goal, "disponibles": counts[allowed].sum(axis=0), "reunidas": taken.astype(int)},
        index=["1", "2", f"{MAX_CLAIM_STRATUM} o más"],
    )
    return chosen[codes], balance


def make_partitions(
    groups: Sequence[int],
    claim_counts: Sequence[int],
    first_phase: Sequence[bool],
    *,
    seed: int,
    test_fraction: float = 0.1,
    folds: int = 5,
) -> pd.DataFrame:
    """Aparta test y reparte las demás noticias en folds, sin dividir ningún grupo.

    Test reúne cerca de ``test_fraction`` de todas las noticias y solo toma
    grupos sin noticias de Seminario I, cuyos resultados ya se conocen. Si esos
    grupos no alcanzan, se detiene: no completa con noticias viejas. Las dos
    divisiones se equilibran por cantidad de afirmaciones (1, 2, 3 o más).
    ``fold`` va de 0 a ``folds - 1`` y vale -1 en test.
    """
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    if not len(groups) == len(claim_counts) == len(first_phase):
        raise ValueError("groups, claim_counts y first_phase deben tener la misma longitud.")
    new = ~np.asarray(first_phase, dtype=bool)
    test, balance = _hold_out(groups, claim_counts, fraction=test_fraction, seed=seed, eligible=new)
    # Un grupo no se divide, así que se tolera una diferencia pequeña con la meta.
    short = balance[balance["meta"] - balance["reunidas"] > np.maximum(1, 0.1 * balance["meta"])]
    if not test.any() or not short.empty:
        detail = "; ".join(
            f"con {label} afirmación(es) se buscan {row.meta:.0f}, hay {row.disponibles:.0f} y se reunieron {row.reunidas:.0f}"
            for label, row in balance.iterrows()
        )
        raise ValueError(
            f"No alcanzan las noticias nuevas para test. Cuentan solo los grupos sin noticias de Seminario I ({detail}). "
            "Anota más noticias nuevas; test no se completa con noticias de Seminario I."
        )

    fold = np.full(len(groups), -1)
    development = np.flatnonzero(~test)
    groups_array, strata = pd.factorize(pd.Series(groups))[0], _claim_strata(claim_counts)
    if len(set(groups_array[development])) < folds:
        raise ValueError(f"Se necesitan al menos {folds} grupos de noticias para los folds.")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for number, (_, held) in enumerate(
        splitter.split(np.zeros(len(development)), strata[development], groups_array[development])
    ):
        fold[development[held]] = number
    return pd.DataFrame({"split": np.where(test, "test", "development"), "fold": fold})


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


def load_development(directory: str | Path) -> pd.DataFrame:
    """Lee las noticias de entrenamiento y validación, con su fold. No abre ``test.csv``."""
    root = Path(directory).expanduser()
    summary = _summary(root)
    frame = _load_split(root, "development", summary)
    if set(frame["fold"]) != set(range(int(summary["folds"]))):
        raise ValueError("Los folds de development.csv no coinciden con split_summary.json.")
    if frame.groupby("event_group")["fold"].nunique().gt(1).any():
        raise ValueError("Un mismo hecho quedó repartido entre dos folds.")
    return frame


def load_test(directory: str | Path) -> pd.DataFrame:
    """Lee ``test.csv`` y comprueba que no comparta noticias ni hechos con los folds."""
    root = Path(directory).expanduser()
    test, development = _load_split(root, "test", _summary(root)), load_development(root)
    for column in ("record_id", "event_group"):
        if set(test[column]) & set(development[column]):
            raise ValueError(f"Hay fuga entre los folds y test en {column}.")
    return test


def fold_split(development: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve el entrenamiento (los demás folds) y la validación (``fold``)."""
    held = development["fold"].eq(fold)
    if not held.any() or held.all():
        raise ValueError(f"El fold {fold} no existe.")
    return development[~held].reset_index(drop=True), development[held].reset_index(drop=True)


def reserve_split(development: pd.DataFrame, *, fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aparta grupos completos para el early stopping del entrenamiento final.

    Devuelve el entrenamiento y la parte reservada, equilibrada por cantidad de
    afirmaciones. Con la misma semilla y los mismos datos, el resultado no cambia.
    """
    held, _ = _hold_out(
        development["event_group"].tolist(), development["reference_claims"].map(len).tolist(), fraction=fraction, seed=seed
    )
    if not held.any() or held.all():
        raise ValueError("No hay grupos suficientes para reservar una parte.")
    return development[~held].reset_index(drop=True), development[held].reset_index(drop=True)
