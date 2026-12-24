"""Grid search, validación cruzada y elección del modelo."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import product
from typing import Any

import pandas as pd

from .registry import ModelSpec, repository_root


METRIC_COLUMNS = (
    "meteor",
    "rouge_l_precision", "rouge_l_recall", "rouge_l_f1",
    "bertscore_precision", "bertscore_recall", "bertscore_f1",
)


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
        if self.method not in {"completo", "lora", "qlora"}:
            raise ValueError(f"Método desconocido: {self.method}.")
        if (self.method == "completo") != (self.lora_r is None):
            raise ValueError("El rango de LoRA se indica solo en los métodos lora y qlora.")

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
    """Combinaciones que se prueban con un modelo. QLoRA usa la misma grilla que LoRA."""
    configs: list[TrainingConfig] = []
    for method in spec.methods:
        values = experiment["grid"]["completo" if method == "completo" else "lora"]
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


def best_configurations(grid: pd.DataFrame) -> pd.DataFrame:
    """Elige, para cada modelo, la combinación con menor pérdida de validación.

    La pérdida solo se compara dentro de un modelo: cada uno usa su tokenizador,
    así que no sirve para ordenar modelos distintos.
    """
    if grid["best_eval_loss"].isna().any():
        raise ValueError("Hay combinaciones sin pérdida de validación.")
    return grid.loc[grid.groupby("model_id", sort=False)["best_eval_loss"].idxmin()].reset_index(drop=True)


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
        for metric in METRIC_COLUMNS:
            row[f"{metric}_media"] = float(group[metric].mean())
            row[f"{metric}_de"] = float(group[metric].std(ddof=1))
        row["puntaje_seleccion"] = float(group[list(selection_metrics)].mean(axis=1).mean())
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["elegido"] = summary.index == summary["puntaje_seleccion"].idxmax()
    return summary
