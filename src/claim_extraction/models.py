"""Carga de tokenizadores y modelos, con LoRA y cuantización a 8 y 4 bits."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .registry import ModelSpec


ORIGINAL_VERSION = "original"
QUANTIZED_VERSIONS = {"8bits": 8, "4bits": 4}


def _dtype_argument(dtype: Any) -> dict[str, Any]:
    """``torch_dtype`` pasó a llamarse ``dtype`` en transformers 4.56."""
    import transformers
    from packaging.version import Version

    name = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    return {name: dtype}


def _source_arguments(spec: ModelSpec, checkpoint: str | Path) -> dict[str, Any]:
    """Revisión fija y código propio, según el checkpoint sea el publicado o uno local."""
    is_base = str(checkpoint) == spec.base_checkpoint
    arguments: dict[str, Any] = {"revision": spec.revision} if is_base else {}
    if spec.trust_remote_code:
        # code_revision fija también el código que se ejecuta, no solo los pesos.
        arguments |= {"trust_remote_code": True, "code_revision": spec.revision}
        if is_base:
            arguments["use_safetensors"] = False
    return arguments


def load_tokenizer(spec: ModelSpec, checkpoint: str | Path | None = None, **kwargs: Any) -> Any:
    from transformers import AutoTokenizer

    checkpoint = checkpoint or spec.base_checkpoint
    if str(checkpoint) == spec.base_checkpoint:
        kwargs["revision"] = spec.revision
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), **kwargs)
    if spec.language:
        tokenizer.src_lang = spec.language
        tokenizer.tgt_lang = spec.language
    return tokenizer


def _quantization_config(bits: int, compute_dtype: Any) -> Any:
    from transformers import BitsAndBytesConfig

    if bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    if bits == 4:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    raise ValueError(f"Solo se cuantiza a 8 o 4 bits, no a {bits}.")


def is_quantized(checkpoint: str | Path) -> bool:
    """Indica si una carpeta guarda un modelo ya cuantizado."""
    path = Path(checkpoint) / "config.json"
    return path.is_file() and "quantization_config" in json.loads(path.read_text(encoding="utf-8"))


def load_model(
    spec: ModelSpec,
    checkpoint: str | Path | None = None,
    *,
    tokenizer: Any,
    device: str,
    bits: int | None = None,
    **kwargs: Any,
) -> Any:
    """Carga un modelo en ``device``; con ``bits`` lo cuantiza al cargarlo.

    Sin cuantizar se fuerza precisión de 32 bits: transformers 5 conserva por
    defecto la del checkpoint, y ajustar pesos guardados en bfloat16 pierde las
    actualizaciones pequeñas. La precisión mixta se activa aparte, al entrenar.
    """
    import torch
    from transformers import AutoModelForSeq2SeqLM

    checkpoint = checkpoint or spec.base_checkpoint
    arguments = {**_source_arguments(spec, checkpoint), **kwargs}
    quantized = bits is not None or is_quantized(checkpoint)
    if quantized:
        compute_dtype = torch.bfloat16 if device == "cuda" else torch.float32
        arguments |= {"device_map": {"": 0 if device == "cuda" else device}, **_dtype_argument(compute_dtype)}
        if bits is not None:
            arguments["quantization_config"] = _quantization_config(bits, compute_dtype)
    else:
        arguments |= _dtype_argument(torch.float32)

    model = AutoModelForSeq2SeqLM.from_pretrained(str(checkpoint), **arguments)
    if not quantized:
        model.to(device)
    configure_generation(model, tokenizer, spec)
    return model


def quantize_checkpoint(
    spec: ModelSpec, checkpoint: str | Path, target: str | Path, *, bits: int, device: str
) -> Path:
    """Guarda en ``target`` una versión cuantizada de un modelo ajustado.

    Hazlo en el tipo de equipo donde se va a usar: la precisión de cálculo queda
    guardada con los pesos (bfloat16 con GPU, 32 bits sin ella).
    """
    if is_quantized(checkpoint):
        raise ValueError(f"{checkpoint} ya está cuantizado; parte del modelo original.")
    target = Path(target)
    if target.exists():
        raise FileExistsError(f"{target} ya existe. No se sobrescribe.")
    tokenizer = load_tokenizer(spec, checkpoint)
    model = load_model(spec, checkpoint, tokenizer=tokenizer, device=device, bits=bits)
    partial = target.with_name(f"{target.name}.tmp")
    shutil.rmtree(partial, ignore_errors=True)
    model.save_pretrained(partial)
    tokenizer.save_pretrained(partial)
    partial.rename(target)  # al final, para no dejar una versión incompleta
    return target


def configure_generation(model: Any, tokenizer: Any, spec: ModelSpec) -> None:
    """Fija el idioma de salida y corrige un valor heredado que transformers ya no acepta.

    Solo se modifica ``generation_config``: transformers 5 rechaza generar si esos
    valores se cambian en ``model.config``.
    """
    generation = model.generation_config
    if getattr(generation, "early_stopping", None) is None:
        generation.early_stopping = False
    if spec.language:
        generation.forced_bos_token_id = tokenizer.convert_tokens_to_ids(spec.language)


def freeze_modules(model: Any, spec: ModelSpec) -> None:
    for name, parameter in model.named_parameters():
        if any(part in name for part in spec.frozen_modules):
            parameter.requires_grad = False


def apply_lora(model: Any, spec: ModelSpec, lora: Mapping[str, Any], *, input_grads: bool) -> Any:
    """Agrega los adaptadores de LoRA; PEFT falla si ninguna capa coincide con las indicadas."""
    from peft import LoraConfig, TaskType, get_peft_model

    if input_grads:
        model.enable_input_require_grads()
    return get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=int(lora["r"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            target_modules=spec.lora_target_modules,
            bias="none",
        ),
    )
