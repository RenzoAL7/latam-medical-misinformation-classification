"""Carga de tokenizadores y modelos, con LoRA, QLoRA y cuantización a 4 bits."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .registry import ModelSpec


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


def _quantization_config(compute_dtype: Any) -> Any:
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_model(
    spec: ModelSpec,
    checkpoint: str | Path | None = None,
    *,
    tokenizer: Any,
    device: str,
    quantize_4bit: bool = False,
    **kwargs: Any,
) -> Any:
    """Carga un modelo en ``device``.

    Sin cuantizar se fuerza precisión de 32 bits: transformers 5 conserva por
    defecto la del checkpoint, y ajustar pesos guardados en bfloat16 pierde las
    actualizaciones pequeñas. La precisión mixta se activa aparte, al entrenar.
    Si ``checkpoint`` contiene un adaptador de QLoRA, se carga sobre su base.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM

    checkpoint = checkpoint or spec.base_checkpoint
    adapter = Path(checkpoint) if (Path(checkpoint) / "adapter_config.json").is_file() else None
    source: str | Path = checkpoint
    if adapter is not None:
        import json

        source = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))["base_model_name_or_path"]
        quantize_4bit = True

    arguments = {**_source_arguments(spec, source), **kwargs}
    if quantize_4bit:
        compute_dtype = torch.bfloat16 if device == "cuda" else torch.float32
        arguments |= {
            "quantization_config": _quantization_config(compute_dtype),
            "device_map": {"": 0 if device == "cuda" else device},
            **_dtype_argument(compute_dtype),
        }
    else:
        arguments |= _dtype_argument(torch.float32)

    auto_class = AutoModelForCausalLM if spec.architecture == "causal" else AutoModelForSeq2SeqLM
    model = auto_class.from_pretrained(str(source), **arguments)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    elif not quantize_4bit:
        model.to(device)
    configure_generation(model, tokenizer, spec)
    return model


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
            task_type=TaskType.CAUSAL_LM if spec.architecture == "causal" else TaskType.SEQ_2_SEQ_LM,
            r=int(lora["r"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            target_modules=spec.lora_target_modules,
            bias="none",
        ),
    )
