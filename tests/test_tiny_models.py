"""Entrena y genera con modelos diminutos de pesos aleatorios, sin descargar nada.

Comprueban que el flujo funciona con la arquitectura y el tokenizador de cada
familia, no la calidad de las salidas. Las noticias son inventadas. Cada caso se
omite si el entorno no tiene esa arquitectura: conviene ejecutarlos en los dos.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("accelerate")

from claim_extraction.experiment import TrainingConfig, load_experiment
from claim_extraction.models import load_model, load_tokenizer
from claim_extraction.registry import ModelSpec, get_model
from claim_extraction.workflow import (
    build_examples,
    generate_claims,
    load_predictions,
    remove_checkpoints,
    save_predictions,
    train_model,
    training_history,
)


CORPUS = [
    "El consumo diario de café se asoció con menor riesgo de cirrosis en adultos.",
    "La vacuna redujo las hospitalizaciones de adultos mayores durante el invierno.",
    "Dormir menos de seis horas se asocia con mayor riesgo de hipertensión.",
    "El suplemento no mejoró la memoria || El ejercicio redujo la presión arterial.",
    "Extrae las afirmaciones médicas de la noticia. Escribe una o más oraciones en español.",
] * 4
LIMITS = {"max_source_length": 48, "max_target_length": 24, "per_device_batch_size": 2}
GENERATION = {"num_beams": 2, "max_new_tokens": 8}
FULL = TrainingConfig("completo", 1e-3, 4)
LORA = TrainingConfig("lora", 1e-3, 4, 4, 8, 0.0)
QLORA = TrainingConfig("qlora", 1e-3, 4, 4, 8, 0.0)


def _frame(prefix: str, count: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "record_id": f"{prefix}-{index}",
                "source_text": f"Noticia {index}. {CORPUS[index % 3]} {CORPUS[(index + 1) % 3]}",
                "reference_claims": [CORPUS[index % 3]] + ([CORPUS[(index + 1) % 3]] if index % 2 else []),
            }
            for index in range(count)
        ]
    )


def _tiny_spec(model_id: str, checkpoint: Path, **changes: object) -> ModelSpec:
    spec = get_model(model_id)
    training = {**spec.training, **LIMITS}
    return replace(
        spec, base_checkpoint=str(checkpoint), trust_remote_code=False, training=training, generation=GENERATION, **changes
    )


def _word_tokenizer(directory: Path, special: list[str], *, bos: str | None = None, **names: str) -> int:
    """Tokenizador BPE pequeño; con ``bos`` agrega ese token al inicio, como Gemma."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        CORPUS,
        trainers.BpeTrainer(
            vocab_size=400, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
        ),
    )
    if bos:
        tokenizer.post_processor = processors.TemplateProcessing(
            single=f"{bos} $A", special_tokens=[(bos, tokenizer.token_to_id(bos))]
        )
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, **names)
    if "<|im_start|>" in special:
        fast.chat_template = (
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
        )
    fast.save_pretrained(directory)
    return len(fast)


def _mbart(directory: Path) -> ModelSpec:
    sentencepiece = pytest.importorskip("sentencepiece")
    corpus = directory / "corpus.txt"
    corpus.write_text("\n".join(CORPUS), encoding="utf-8")
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(directory / "sentencepiece.bpe"), vocab_size=120,
        hard_vocab_limit=False, minloglevel=2
    )
    # Igual que el repositorio publicado: solo el modelo de SentencePiece y el nombre de la clase.
    (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "MBart50Tokenizer"}), encoding="utf-8")
    config = transformers.MBartConfig(
        vocab_size=200, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=128, decoder_start_token_id=2, forced_eos_token_id=2,
    )
    transformers.MBartForConditionalGeneration(config).save_pretrained(directory)
    # El config.json publicado conserva parámetros de generación antiguos.
    path = directory / "config.json"
    legacy = {"early_stopping": True, "num_beams": 5, "max_length": 200}
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **legacy}), encoding="utf-8")
    return _tiny_spec("mbart50_es", directory)


def _t5(directory: Path) -> ModelSpec:
    """T5 estándar en lugar del código propio de HPLT, que no se ejecuta en las pruebas."""
    size = _word_tokenizer(directory, ["<pad>", "</s>", "<unk>"], pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    config = transformers.T5Config(
        vocab_size=size, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )
    transformers.T5ForConditionalGeneration(config).save_pretrained(directory)
    return _tiny_spec("hplt_t5_es", directory, lora_target_modules=["q", "k", "v", "o"], append_eos=True)


def _t5gemma2(directory: Path) -> ModelSpec:
    if not hasattr(transformers, "T5Gemma2ForConditionalGeneration"):
        pytest.skip("Este entorno no tiene T5Gemma 2.")
    size = _word_tokenizer(
        directory, ["<pad>", "<eos>", "<bos>", "<unk>"], bos="<bos>",
        pad_token="<pad>", eos_token="<eos>", bos_token="<bos>", unk_token="<unk>",
    )
    text = dict(
        vocab_size=size, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, max_position_embeddings=128, query_pre_attn_scalar=8,
        layer_types=["sliding_attention", "full_attention"], pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )
    vision = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14)
    config = transformers.T5Gemma2Config(
        encoder={"text_config": text, "vision_config": vision, "mm_tokens_per_image": 4, "boi_token_index": 5, "eoi_token_index": 6},
        decoder=text, image_token_index=7, eoi_token_index=6,
    )
    transformers.T5Gemma2ForConditionalGeneration(config).save_pretrained(directory)
    return _tiny_spec("t5gemma2_270m", directory)


def _qwen(directory: Path) -> ModelSpec:
    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("Este entorno no tiene Qwen 3.5.")
    pytest.importorskip("bitsandbytes")
    size = _word_tokenizer(
        directory, ["<|endoftext|>", "<|im_start|>", "<|im_end|>"], pad_token="<|endoftext|>", eos_token="<|im_end|>"
    )
    text = dict(
        vocab_size=size, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"], max_position_embeddings=256, tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 0], "partial_rotary_factor": 0.25, "mrope_interleaved": True},
        eos_token_id=0,
    )
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32, patch_size=16, num_position_embeddings=16, deepstack_visual_indexes=[])
    config = transformers.Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)
    # Se guarda el modelo completo, como el publicado, y el flujo carga solo la parte de texto.
    transformers.Qwen3_5ForConditionalGeneration(config).save_pretrained(directory)
    return _tiny_spec("qwen35_4b", directory)


FAMILIES = {"mbart": _mbart, "t5": _t5, "t5gemma2": _t5gemma2, "qwen": _qwen}


@pytest.mark.parametrize(
    ("family", "config"),
    [("mbart", FULL), ("mbart", LORA), ("t5", FULL), ("t5", LORA), ("t5gemma2", FULL), ("t5gemma2", LORA), ("qwen", QLORA)],
    ids=lambda value: value if isinstance(value, str) else value.method,
)
def test_family_trains_reloads_and_generates(family: str, config: TrainingConfig, tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    spec = FAMILIES[family](base)
    experiment = {**load_experiment(), "max_epochs": 2}
    # Ocho noticias llenan justo dos lotes de cuatro: transformers 4.46 redondea hacia abajo los
    # pasos por época, y con un lote incompleto la última época quedaría cortada.
    arguments = dict(
        spec=spec, config=config, experiment=experiment, train=_frame("train", 8), validation=_frame("val", 3),
        run_dir=tmp_path / "run", stage="grid", device="cpu",
    )
    manifest = train_model(**arguments)

    assert manifest["epochs_run"] == 2
    assert manifest["best_eval_loss"] > 0
    assert (manifest["parameters_trainable"] < manifest["parameters_total"]) or family in {"mbart", "t5"}
    if config.method != "completo":
        assert manifest["parameters_trainable"] < manifest["parameters_total"] / 2
    assert len([row for row in training_history(tmp_path / "run")["log_history"] if "eval_loss" in row]) == 2
    assert not list((tmp_path / "run").glob("checkpoint-*"))
    # Al retomar no se vuelve a entrenar; con otra configuración se detiene.
    assert train_model(**arguments) == manifest
    with pytest.raises(ValueError, match="otra configuración"):
        train_model(**{**arguments, "stage": "final"})

    test = _frame("test", 3)
    predictions = generate_claims(spec=spec, checkpoint=tmp_path / "run" / "best", frame=test, device="cpu")
    assert predictions["record_id"].tolist() == test["record_id"].tolist()
    save_predictions(predictions, tmp_path / "run" / "predictions.csv")
    assert load_predictions(tmp_path / "run" / "predictions.csv")["claims"].tolist() == predictions["claims"].tolist()

    remove_checkpoints(tmp_path / "run")
    assert not (tmp_path / "run" / "best").exists()
    assert (tmp_path / "run" / "training_manifest.json").is_file()


@pytest.mark.parametrize("family", list(FAMILIES))
def test_targets_end_with_the_stop_token_and_loss_ignores_the_prompt(family: str, tmp_path: Path) -> None:
    spec = FAMILIES[family](tmp_path)
    tokenizer = load_tokenizer(spec)
    frame = _frame("train", 2)
    for example, claims in zip(build_examples(spec, tokenizer, frame), frame["reference_claims"], strict=True):
        target = [token for token in example["labels"] if token != -100]
        assert target[-1] == tokenizer.eos_token_id
        assert len(target) <= LIMITS["max_target_length"]
        if spec.architecture == "causal":
            assert example["labels"][0] == -100
            assert len(example["labels"]) == len(example["input_ids"])
            assert "<think>\n\n</think>" in tokenizer.decode(example["input_ids"])


def test_qwen_text_weights_come_from_the_full_checkpoint(tmp_path: Path) -> None:
    """El checkpoint publicado trae visión y texto; ningún peso de texto debe quedar aleatorio."""
    spec = _qwen(tmp_path)
    full = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(tmp_path, dtype=torch.float32)
    text = load_model(spec, tokenizer=load_tokenizer(spec), device="cpu")
    source = full.model.language_model.state_dict()
    loaded = text.model.state_dict()
    assert set(source) == set(loaded)
    assert all(torch.equal(source[name], loaded[name]) for name in source)


def test_t5gemma2_lora_leaves_vision_out(tmp_path: Path) -> None:
    from claim_extraction.models import apply_lora

    spec = _t5gemma2(tmp_path)
    model = load_model(spec, tokenizer=load_tokenizer(spec), device="cpu")
    adapted = apply_lora(model, spec, {"r": 4, "alpha": 8, "dropout": 0.0}, input_grads=False)
    names = [name for name, parameter in adapted.named_parameters() if parameter.requires_grad]
    assert names and not any("vision" in name for name in names)
    assert any("encoder" in name for name in names) and any("decoder" in name for name in names)
