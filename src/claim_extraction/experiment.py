"""Grid search, validación cruzada y elección del modelo."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import product
from typing import Any

import pandas as pd

from .registry import ModelSpec, repository_root


# Promedio de METEOR y ROUGE-L F1: empareja las afirmaciones, elige el modelo y se compara con Wilcoxon.
SIMILARITY = "similitud"
METRIC_COLUMNS = (
    SIMILARITY,
    "meteor",
    "rouge_l_precision", "rouge_l_recall", "rouge_l_f1",
    "bertscore_precision", "bertscore_recall", "bertscore_f1",
)
# Solo se calculan si configs/experiment.json fija ``claim_match_threshold``.
CLAIM_METRIC_COLUMNS = ("precision_afirmaciones", "recall_afirmaciones", "f1_afirmaciones")


@dataclass(frozen=True)
class TrainingConfig:
    """Una combinación de la grilla. Los campos de LoRA quedan en None con ajuste completo."""

    method: str
    learning_rate: float
    effective_batch_size: int
    lora_r: int | None = None
    lora_alpha: int | None = None
    lora_dropout: float | None = None

    def __post_init__(self) -> None:
        if self.method not in {"completo", "lora"}:
            raise ValueError(f"Método desconocido: {self.method}.")
        if (self.method == "completo") != (self.lora_r is None):
            raise ValueError("El rango de LoRA se indica solo en el método lora.")

    @property
    def config_id(self) -> str:
        suffix = "" if self.lora_r is None else f"_r{self.lora_r}"
        return f"{self.method}_lr{self.learning_rate:.0e}_b{self.effective_batch_size}{suffix}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_experiment() -> dict[str, Any]:
    path = repository_root() / "configs" / "experiment.json"
    return json.loads(path.read_text(encoding="utf-8"))


def grid_for(spec: ModelSpec, experiment: Mapping[str, Any]) -> list[TrainingConfig]:
    """Combinaciones que se prueban con un modelo."""
    configs: list[TrainingConfig] = []
    for method in spec.methods:
        values = experiment["grid"][method]
        if method == "completo":
            configs += [
                TrainingConfig(method, rate, batch)
                for rate, batch in product(values["learning_rate"], values["effective_batch_size"])
            ]
        else:
            configs += [
                TrainingConfig(method, rate, batch, rank, values["alpha"], values["dropout"])
                for rate, batch, rank in product(
                    values["learning_rate"], values["effective_batch_size"], values["r"]
                )
            ]
    if len({config.config_id for config in configs}) != len(configs):
        raise ValueError(f"La grilla de {spec.id} tiene combinaciones repetidas.")
    return configs


def metric_columns(scores: pd.DataFrame) -> list[str]:
    """Métricas presentes en una tabla de puntajes, en el orden en que se reportan."""
    return [column for column in (*METRIC_COLUMNS, *CLAIM_METRIC_COLUMNS) if column in scores]


def readable_summary(table: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Tabla para leer: las columnas indicadas y cada métrica como media ± desviación estándar."""
    shown = table[list(columns)].copy()
    for metric in (*METRIC_COLUMNS, *CLAIM_METRIC_COLUMNS):
        if f"{metric}_media" in table:
            shown[metric] = [
                f"{mean:.3f}" if pd.isna(deviation) else f"{mean:.3f} ± {deviation:.3f}"
                for mean, deviation in zip(table[f"{metric}_media"], table[f"{metric}_de"], strict=True)
            ]
    return shown


def best_configurations(grid: pd.DataFrame, *, per_method: bool = False) -> pd.DataFrame:
    """Elige, para cada modelo, la combinación con menor pérdida de validación.

    Con ``per_method`` devuelve la mejor de cada estrategia (completo y LoRA).

    La pérdida solo se compara dentro de un modelo: cada uno usa su tokenizador,
    así que no sirve para ordenar modelos distintos.
    """
    if grid["best_eval_loss"].isna().any():
        raise ValueError("Hay combinaciones sin pérdida de validación.")
    keys = ["model_id", "method"] if per_method else ["model_id"]
    return grid.loc[grid.groupby(keys, sort=False)["best_eval_loss"].idxmin()].reset_index(drop=True)


def cross_validation_summary(
    fold_scores: pd.DataFrame, *, folds: int, selection_metrics: Sequence[str]
) -> pd.DataFrame:
    """Media y desviación estándar muestral de cada métrica, y el modelo elegido.

    ``fold_scores`` trae una fila por modelo y fold. El puntaje de selección es el
    promedio de ``selection_metrics``; si hay empate gana el primer modelo.
    """
    expected = set(range(folds))
    rows = []
    for model_id, group in fold_scores.groupby("model_id", sort=False):
        if set(group["fold"]) != expected or len(group) != folds:
            raise ValueError(f"{model_id} no tiene exactamente un resultado por cada uno de los {folds} folds.")
        row: dict[str, Any] = {
            "model_id": model_id,
            "model_display_name": group["model_display_name"].iloc[0],
            "config_id": group["config_id"].iloc[0],
        }
        for metric in metric_columns(fold_scores):
            row[f"{metric}_media"] = float(group[metric].mean())
            row[f"{metric}_de"] = float(group[metric].std(ddof=1))
        row["puntaje_seleccion"] = float(group[list(selection_metrics)].mean(axis=1).mean())
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["elegido"] = summary.index == summary["puntaje_seleccion"].idxmax()
    return summary
