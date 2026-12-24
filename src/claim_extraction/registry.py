"""Registro explícito de los modelos y del entorno que necesita cada uno."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    base_checkpoint: str
    revision: str
    source_url: str
    architecture: str  # "seq2seq" (encoder-decoder) o "causal" (solo decoder)
    transformers: str  # versiones admitidas, con la sintaxis de pip
    methods: list[str]  # "completo", "lora" o "qlora"
    lora_target_modules: list[str] | str  # nombres de capa o expresión regular
    training: dict[str, Any]
    generation: dict[str, Any]
    notes: str
    trust_remote_code: bool = False
    append_eos: bool = False  # el tokenizador no cierra la salida con el token de fin
    language: str | None = None
    prompt: str | None = None
    frozen_modules: list[str] = field(default_factory=list)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def registry_path() -> Path:
    return repository_root() / "configs" / "models.json"


def load_registry() -> dict[str, ModelSpec]:
    payload = json.loads(registry_path().read_text(encoding="utf-8"))
    specs = [ModelSpec(**item) for item in payload["models"]]
    return {spec.id: spec for spec in specs}


def get_model(model_id: str) -> ModelSpec:
    registry = load_registry()
    try:
        return registry[model_id]
    except KeyError as exc:
        available = ", ".join(sorted(registry))
        raise ValueError(f"Modelo desconocido: {model_id}. Disponibles: {available}") from exc


def environment_issue(spec: ModelSpec) -> str | None:
    """Explica por qué este entorno no puede ejecutar el modelo, o devuelve None."""
    from importlib.metadata import PackageNotFoundError, version

    from packaging.specifiers import SpecifierSet

    try:
        installed = version("transformers")
    except PackageNotFoundError:
        return "falta instalar transformers"
    if not SpecifierSet(spec.transformers).contains(installed, prereleases=True):
        return f"necesita transformers {spec.transformers} y este entorno tiene {installed}"
    if "qlora" in spec.methods:
        try:
            version("bitsandbytes")
        except PackageNotFoundError:
            return "falta instalar bitsandbytes"
    return None
