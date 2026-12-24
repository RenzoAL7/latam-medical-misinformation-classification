"""Entrenamiento, generación y evaluación para los notebooks de Seminario II.

Los notebooks muestran la secuencia del experimento; estas funciones resuelven un
entrenamiento, una generación o una evaluación a la vez y permiten retomarlos.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .data import fingerprint, validate_reference_table
from .experiment import TrainingConfig, grid_for
from .metrics import bertscore_prf, meteor, operational_diagnostics, score_articles, summarize_articles
from .models import apply_lora, freeze_modules, load_model, load_tokenizer
from .registry import ModelSpec
from .text import claims_to_cell, input_for_model, join_claims, parse_annotated_claims, split_claims


MANIFEST_NAME = "training_manifest.json"
PREDICTIONS_NAME = "predictions.csv"
GRADIENT_CHECKPOINTING_KWARGS = {"use_reentrant": False}


def utc_now() -> str:
    """Marca temporal de procedencia para manifiestos locales, no para nombres."""
    return datetime.now(timezone.utc).isoformat()


def write_json(path: str | Path, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def training_history(model_dir: str | Path) -> dict[str, Any]:
    """Lee el historial de pérdidas por época de un entrenamiento terminado."""
    path = Path(model_dir).expanduser() / "trainer_state.json"
    if not path.is_file():
        raise FileNotFoundError(f"No hay trainer_state.json en {path.parent}.")
    return json.loads(path.read_text(encoding="utf-8"))


def bf16_supported() -> bool:
    """Indica si hay una GPU CUDA con soporte bfloat16 (Ampere o posterior)."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def available_device() -> str:
    """Devuelve el dispositivo preferido sin requerir Torch al importar el módulo."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def release_accelerator_memory() -> None:
    """Libera la memoria del acelerador entre modelos entrenados en una misma sesión.

    El notebook 03 entrena muchas combinaciones seguidas en un solo kernel; sin
    esto, la caché de MPS o CUDA de un modelo puede dejar sin memoria al siguiente.
    """
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()


# --- Preparación de los ejemplos ---------------------------------------------------


def _prompt_parts(spec: ModelSpec, tokenizer: Any) -> tuple[list[int], list[int]]:
    """Tokens que van antes y después de la noticia en un modelo decoder."""
    mark = "{noticia}"
    if not spec.prompt or mark not in spec.prompt:
        raise ValueError(f"{spec.id} necesita un prompt con {mark}.")
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": spec.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = rendered.split(mark)
    return tuple(tokenizer(part, add_special_tokens=False)["input_ids"] for part in (before, after))


def encode_sources(spec: ModelSpec, tokenizer: Any, texts: Sequence[str]) -> list[list[int]]:
    """Convierte las noticias en tokens. Solo se recorta la noticia, nunca la instrucción."""
    limit = int(spec.training["max_source_length"])
    if spec.architecture == "causal":
        before, after = _prompt_parts(spec, tokenizer)
        return [
            before + tokenizer(text, add_special_tokens=False, truncation=True, max_length=limit)["input_ids"] + after
            for text in texts
        ]
    return [tokenizer(text, truncation=True, max_length=limit)["input_ids"] for text in texts]


def encode_targets(spec: ModelSpec, tokenizer: Any, texts: Sequence[str]) -> list[list[int]]:
    """Convierte las afirmaciones en tokens y asegura que terminen con el token de fin.

    El tokenizador de Gemma no agrega ese token y un modelo decoder tampoco lo
    recibe solo; sin él, el modelo no aprende cuándo dejar de escribir.
    """
    limit = int(spec.training["max_target_length"])
    if spec.append_eos or spec.architecture == "causal":
        return [
            tokenizer(text, add_special_tokens=False, truncation=True, max_length=limit - 1)["input_ids"]
            + [tokenizer.eos_token_id]
            for text in texts
        ]
    return [tokenizer(text_target=text, truncation=True, max_length=limit)["input_ids"] for text in texts]


def build_examples(spec: ModelSpec, tokenizer: Any, frame: pd.DataFrame) -> list[dict[str, list[int]]]:
    sources = encode_sources(spec, tokenizer, [input_for_model(row) for row in frame.to_dict(orient="records")])
    targets = encode_targets(spec, tokenizer, [join_claims(claims) for claims in frame["reference_claims"]])
    examples = []
    for source, target in zip(sources, targets, strict=True):
        if spec.architecture == "causal":
            # La pérdida se calcula solo sobre las afirmaciones: -100 excluye la instrucción y la noticia.
            ids, labels = source + target, [-100] * len(source) + target
        else:
            ids, labels = source, target
        examples.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    return examples


def token_lengths(spec: ModelSpec, tokenizer: Any, frame: pd.DataFrame) -> pd.DataFrame:
    """Cuenta los tokens de noticias y afirmaciones sin recortar, para revisar los límites."""
    sources = [input_for_model(row) for row in frame.to_dict(orient="records")]
    targets = [join_claims(claims) for claims in frame["reference_claims"]]
    count = lambda texts: [len(tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]) for text in texts]
    return pd.DataFrame({"tokens_noticia": count(sources), "tokens_afirmaciones": count(targets)})


# --- Entrenamiento -----------------------------------------------------------------


def _training_arguments(
    arguments_class: Any,
    *,
    spec: ModelSpec,
    config: TrainingConfig,
    experiment: Mapping[str, Any],
    output_dir: Path,
    seed: int,
    use_cpu: bool,
    bf16: bool,
) -> Any:
    batch_size = int(spec.training["per_device_batch_size"])
    if config.effective_batch_size % batch_size:
        raise ValueError(
            f"El lote efectivo ({config.effective_batch_size}) debe ser múltiplo del microlote ({batch_size})."
        )
    values: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(experiment["max_epochs"]),
        "learning_rate": config.learning_rate,
        "weight_decay": float(experiment["weight_decay"]),
        "warmup_steps": int(experiment["warmup_steps"]),
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": config.effective_batch_size // batch_size,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_only_model": True,
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "prediction_loss_only": True,
        "logging_strategy": "steps",
        "logging_steps": 10,
        "report_to": [],
        "seed": seed,
        "data_seed": seed,
        "dataloader_num_workers": 0,
        "use_cpu": use_cpu,
    }
    if spec.training["gradient_checkpointing"]:
        values |= {"gradient_checkpointing": True, "gradient_checkpointing_kwargs": GRADIENT_CHECKPOINTING_KWARGS}
    if bf16:
        values["bf16"] = True
    return arguments_class(**values)


def _make_training_progress_callback(
    callback_base: type[Any],
    *,
    reporter: Callable[[int, int, int], None] | None,
    every_percent: int,
) -> Any | None:
    """Crea un callback ligero para mostrar hitos de entrenamiento en notebooks."""
    if not 1 <= every_percent <= 100:
        raise ValueError("progress_every_percent debe estar entre 1 y 100.")
    if reporter is None:
        return None

    class TrainingProgressCallback(callback_base):
        def __init__(self) -> None:
            self.last_reported_percent = -1

        def _report(self, state: Any) -> None:
            if not getattr(state, "is_local_process_zero", True):
                return
            total_steps = int(getattr(state, "max_steps", 0) or 0)
            if total_steps < 1:
                return
            current_steps = max(0, int(getattr(state, "global_step", 0) or 0))
            percent = min(100, int(100 * current_steps / total_steps))
            if percent == self.last_reported_percent:
                return
            crossed_interval = percent // every_percent > self.last_reported_percent // every_percent
            if percent == 100 or self.last_reported_percent < 0 or crossed_interval:
                reporter(percent, current_steps, total_steps)
                self.last_reported_percent = percent

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            self._report(state)
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            self._report(state)
            return control

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            self._report(state)
            return control

    return TrainingProgressCallback()


def training_identity(
    *,
    stage: str,
    spec: ModelSpec,
    config: TrainingConfig,
    experiment: Mapping[str, Any],
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> dict[str, Any]:
    """Lo que define un entrenamiento. Si algo cambia, no se puede reutilizar el anterior."""
    return {
        "stage": stage,
        "model_id": spec.id,
        "base_checkpoint": spec.base_checkpoint,
        "revision": spec.revision,
        "config": config.to_dict(),
        "limits": {key: int(spec.training[key]) for key in ("max_source_length", "max_target_length")},
        "seed": int(experiment["seed"]),
        "max_epochs": experiment["max_epochs"],
        "early_stopping_patience": experiment["early_stopping_patience"],
        "weight_decay": experiment["weight_decay"],
        "warmup_steps": experiment["warmup_steps"],
        "train_fingerprint": fingerprint(train),
        "validation_fingerprint": fingerprint(validation),
    }


def finished_manifest(run_dir: str | Path, identity: Mapping[str, Any]) -> dict[str, Any] | None:
    """Devuelve el manifiesto si el entrenamiento ya terminó, o None si falta hacerlo."""
    path = Path(run_dir) / MANIFEST_NAME
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    changed = sorted(key for key, value in identity.items() if manifest["identity"].get(key) != value)
    if changed:
        raise ValueError(
            f"{path.parent} se entrenó con otra configuración o con otros datos ({', '.join(changed)}). "
            "Mueve esa carpeta antes de volver a entrenar; no se sobrescribe."
        )
    return manifest


def grid_dir(runs_dir: str | Path, model_id: str, config: TrainingConfig) -> Path:
    return Path(runs_dir) / "grid" / model_id / config.config_id


def fold_dir(runs_dir: str | Path, model_id: str, fold: int) -> Path:
    return Path(runs_dir) / "folds" / model_id / f"fold_{fold}"


def grid_results(
    runs_dir: str | Path,
    specs: Sequence[ModelSpec],
    experiment: Mapping[str, Any],
    development: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Reúne el grid search guardado, venga del entorno que venga.

    Devuelve los resultados de los modelos con la grilla completa y, para los
    demás, las combinaciones que faltan.
    """
    rows: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {}
    for spec in specs:
        model_rows = []
        for config in grid_for(spec, experiment):
            identity = training_identity(
                stage="grid", spec=spec, config=config, experiment=experiment,
                train=development["train"], validation=development["validation"],
            )
            manifest = finished_manifest(grid_dir(runs_dir, spec.id, config), identity)
            if manifest is None:
                missing.setdefault(spec.id, []).append(config.config_id)
                continue
            columns = ("model_id", "model_display_name", "config_id", "best_eval_loss", "best_epoch", "epochs_run", "minutes")
            model_rows.append({**{key: manifest[key] for key in columns}, "config": config})
        if spec.id not in missing:
            rows += model_rows
    return pd.DataFrame(rows), missing


def train_model(
    *,
    spec: ModelSpec,
    config: TrainingConfig,
    experiment: Mapping[str, Any],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    run_dir: str | Path,
    stage: str,
    device: str | None = None,
    bf16: bool = False,
    cache_dir: str | Path | None = None,
    progress_reporter: Callable[[int, int, int], None] | None = None,
    progress_every_percent: int = 10,
) -> dict[str, Any]:
    """Entrena una combinación y guarda en ``best/`` la época con menor pérdida de validación."""
    if config.method not in spec.methods:
        raise ValueError(f"{spec.id} no admite el método {config.method}.")
    train, validation = validate_reference_table(train), validate_reference_table(validation)
    if train.empty or validation.empty:
        raise ValueError("Entrenamiento y validación deben tener al menos una noticia.")
    identity = training_identity(
        stage=stage, spec=spec, config=config, experiment=experiment, train=train, validation=validation
    )
    directory = Path(run_dir).expanduser()
    finished = finished_manifest(directory, identity)
    if finished is not None:
        return finished

    from transformers import (
        DataCollatorForSeq2Seq,
        EarlyStoppingCallback,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    device = device or available_device()
    if bf16 and not bf16_supported():
        raise RuntimeError("bf16 requiere una GPU CUDA compatible (RTX 30xx o posterior).")
    seed = int(experiment["seed"])
    set_seed(seed)
    # Un intento interrumpido no deja manifiesto: se empieza de nuevo.
    remove_checkpoints(directory)
    directory.mkdir(parents=True, exist_ok=True)

    cache = {"cache_dir": str(cache_dir)} if cache_dir else {}
    tokenizer = load_tokenizer(spec, **cache)
    tokenizer.padding_side = "right"
    quantized = config.method == "qlora"
    model = load_model(spec, tokenizer=tokenizer, device=device, quantize_4bit=quantized, **cache)
    freeze_modules(model, spec)
    checkpointing = bool(spec.training["gradient_checkpointing"])
    # La caché de generación no se usa al entrenar y es incompatible con gradient checkpointing.
    use_cache = getattr(model.config, "use_cache", None)
    if checkpointing:
        model.config.use_cache = False
    if quantized:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=checkpointing,
            gradient_checkpointing_kwargs=GRADIENT_CHECKPOINTING_KWARGS,
        )
    if config.lora_r is not None:
        model = apply_lora(
            model,
            spec,
            {"r": config.lora_r, "alpha": config.lora_alpha, "dropout": config.lora_dropout},
            input_grads=checkpointing and not quantized,
        )
    parameters = [(parameter.numel(), parameter.requires_grad) for parameter in model.parameters()]

    callbacks: list[Any] = [EarlyStoppingCallback(early_stopping_patience=int(experiment["early_stopping_patience"]))]
    progress = _make_training_progress_callback(
        TrainerCallback, reporter=progress_reporter, every_percent=progress_every_percent
    )
    if progress is not None:
        callbacks.append(progress)
    trainer = Trainer(
        model=model,
        args=_training_arguments(
            TrainingArguments,
            spec=spec,
            config=config,
            experiment=experiment,
            output_dir=directory,
            seed=seed,
            use_cpu=device == "cpu",
            bf16=bf16,
        ),
        train_dataset=build_examples(spec, tokenizer, train),
        eval_dataset=build_examples(spec, tokenizer, validation),
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=None if spec.architecture == "causal" else model
        ),
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    started = datetime.now(timezone.utc)
    trainer.train()
    minutes = (datetime.now(timezone.utc) - started).total_seconds() / 60

    best_dir = directory / "best"
    if checkpointing:
        trainer.model.config.use_cache = use_cache
    if config.method == "lora":
        # Se fusiona el adaptador para que la inferencia cargue un checkpoint normal.
        trainer.model.merge_and_unload().save_pretrained(best_dir)
    else:
        # Con QLoRA se guarda solo el adaptador: fusionarlo en pesos de 4 bits pierde precisión.
        trainer.model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    trainer.state.save_to_json(str(directory / "trainer_state.json"))
    remove_checkpoints(directory, keep_best=True)

    evaluations = [row for row in trainer.state.log_history if "eval_loss" in row]
    best = min(evaluations, key=lambda row: row["eval_loss"])
    manifest = {
        "identity": identity,
        "model_id": spec.id,
        "model_display_name": spec.display_name,
        "config_id": config.config_id,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "device": device,
        "precision": "bf16" if bf16 else "fp32",
        "best_eval_loss": float(best["eval_loss"]),
        "best_epoch": round(best["epoch"]),
        "epochs_run": round(evaluations[-1]["epoch"]),
        "parameters_total": sum(count for count, _ in parameters),
        "parameters_trainable": sum(count for count, trainable in parameters if trainable),
        "minutes": round(minutes, 2),
        "finished_at_utc": utc_now(),
    }
    write_json(directory / MANIFEST_NAME, manifest)
    return manifest


def remove_checkpoints(run_dir: str | Path, *, keep_best: bool = False) -> None:
    """Borra los pesos de una corrida; el manifiesto, el historial y las predicciones quedan."""
    root = Path(run_dir).expanduser()
    for path in [*root.glob("checkpoint-*"), *([] if keep_best else [root / "best"])]:
        if path.is_dir():
            shutil.rmtree(path)


# --- Generación --------------------------------------------------------------------


def generate_claims(
    *,
    spec: ModelSpec,
    checkpoint: str | Path,
    frame: pd.DataFrame,
    batch_size: int | None = None,
    device: str | None = None,
    quantize_4bit: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Genera la lista de afirmaciones de cada noticia con un modelo ya ajustado."""
    import torch

    if frame.empty:
        raise ValueError("No hay noticias para generar.")
    if not Path(checkpoint).is_dir():
        raise FileNotFoundError(checkpoint)
    device = device or available_device()
    batch_size = batch_size or int(spec.training["per_device_batch_size"])
    cache = {"cache_dir": str(cache_dir)} if cache_dir else {}
    tokenizer = load_tokenizer(spec, checkpoint)
    causal = spec.architecture == "causal"
    # Un decoder continúa desde el último token, así que el relleno va a la izquierda.
    tokenizer.padding_side = "left" if causal else "right"
    model = load_model(spec, checkpoint, tokenizer=tokenizer, device=device, quantize_4bit=quantize_4bit, **cache)
    model.eval()
    options = {**spec.generation, "do_sample": False, "use_cache": True}
    if causal:
        options |= {"eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id}

    records = frame.to_dict(orient="records")
    sources = encode_sources(spec, tokenizer, [input_for_model(record) for record in records])
    rows = []
    for start in range(0, len(records), batch_size):
        batch = tokenizer.pad({"input_ids": sources[start : start + batch_size]}, return_tensors="pt").to(device)
        inputs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
        with torch.inference_mode():
            output = model.generate(**inputs, **options)
        if causal:
            output = output[:, inputs["input_ids"].shape[1] :]
        for record, text in zip(
            records[start : start + batch_size], tokenizer.batch_decode(output, skip_special_tokens=True), strict=True
        ):
            rows.append({"record_id": str(record["record_id"]), "salida": text.strip(), "claims": split_claims(text)})
    return pd.DataFrame(rows)


def save_predictions(predictions: pd.DataFrame, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".tmp")
    predictions.assign(claims=predictions["claims"].map(claims_to_cell)).to_csv(partial, index=False, encoding="utf-8")
    # Se renombra al final: si la corrida se corta, no queda un CSV incompleto.
    partial.replace(target)


def load_predictions(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    frame["claims"] = pd.Series([parse_annotated_claims(value) for value in frame["claims"]], dtype=object)
    return frame


def claim_test_use(path: str | Path, identity: Mapping[str, Any]) -> None:
    """Registra qué modelo se evalúa en test e impide evaluar otro después.

    Repetir la misma evaluación está permitido, por si la corrida se interrumpe.
    """
    register = Path(path)
    if register.is_file():
        used = json.loads(register.read_text(encoding="utf-8"))["identity"]
        if used != dict(identity):
            raise RuntimeError(
                f"Test ya se usó con {used.get('model_id')} ({register}). "
                "El protocolo permite evaluar un solo modelo en test."
            )
        return
    write_json(register, {"identity": dict(identity), "used_at_utc": utc_now()})


# --- Evaluación --------------------------------------------------------------------


def evaluate_predictions(
    predictions: pd.DataFrame,
    references: pd.DataFrame,
    *,
    bertscore_scorer: Callable[[list[str], list[str]], list[tuple[float, float, float]]] = bertscore_prf,
    meteor_scorer: Callable[[object, object], float] = meteor,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Compara predicciones y referencias. Devuelve resumen, puntajes por noticia y pares."""
    references = validate_reference_table(references)
    if predictions["record_id"].duplicated().any():
        raise ValueError("Hay predicciones duplicadas para una noticia.")
    if set(predictions["record_id"]) != set(references["record_id"]):
        raise ValueError("Las predicciones no cubren exactamente las noticias de referencia.")
    outputs = dict(zip(predictions["record_id"], predictions["claims"], strict=True))
    rows = [
        {"record_id": record_id, "reference_claims": claims, "claims": outputs[record_id]}
        for record_id, claims in zip(references["record_id"], references["reference_claims"], strict=True)
    ]
    scored, pairs = score_articles(rows, bertscore_scorer=bertscore_scorer, meteor_scorer=meteor_scorer)
    summary = summarize_articles(scored) | operational_diagnostics([row["claims"] for row in rows])
    return summary, pd.DataFrame(scored), pd.DataFrame(pairs)
