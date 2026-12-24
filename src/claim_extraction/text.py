"""Normalización del texto de entrada y de las listas de afirmaciones."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping


# Separa las afirmaciones en la salida del modelo y en la hoja de anotación. Es visible a
# propósito: el tokenizador de mBART-50 convierte los saltos de línea en espacios.
CLAIM_SEPARATOR = " || "
_SEPARATOR_PATTERN = re.compile(r"\s*\|\s*\|\s*")


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def build_source_text(title: object, body: object) -> str:
    parts = [clean_text(title), clean_text(body)]
    return "\n\n".join(part for part in parts if part)


def input_for_model(record: Mapping[str, object]) -> str:
    source_text = clean_text(record.get("source_text"))
    if source_text:
        return source_text
    return build_source_text(record.get("title", ""), record.get("body", ""))


def claim_key(claim: object) -> str:
    """Forma canónica para detectar afirmaciones repetidas: sin mayúsculas ni puntuación."""
    return " ".join(re.findall(r"\w+", clean_text(claim).casefold(), flags=re.UNICODE))


def unique_claims(claims: Iterable[object]) -> list[str]:
    """Limpia las afirmaciones, conserva su orden y quita las vacías y las repetidas."""
    kept: list[str] = []
    seen: set[str] = set()
    for claim in claims:
        text = clean_text(claim)
        key = claim_key(text)
        if key and key not in seen:
            seen.add(key)
            kept.append(text)
    return kept


def join_claims(claims: Iterable[object]) -> str:
    """Une las afirmaciones en el texto que aprende a generar el modelo."""
    return CLAIM_SEPARATOR.join(unique_claims(claims))


def split_claims(text: object) -> list[str]:
    """Separa la salida de un modelo o una celda de la hoja en afirmaciones."""
    return unique_claims(_SEPARATOR_PATTERN.split(clean_text(text)))


def parse_annotated_claims(value: object) -> list[str]:
    """Lee una o más afirmaciones anotadas.

    Label Studio exporta un texto simple si hay una sola y una lista JSON si hay
    varias; en la hoja de cálculo se separan con ``||``.
    """
    if isinstance(value, (list, tuple)):
        return unique_claims(value)
    text = clean_text(value)
    if text.startswith("[") and text.endswith("]"):
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, list):
            return unique_claims(decoded)
    return split_claims(text)


def claims_to_cell(claims: Iterable[object]) -> str:
    """Guarda la lista en una celda CSV como JSON."""
    return json.dumps(unique_claims(claims), ensure_ascii=False)
