"""Fichas de modelos, grid search, validación cruzada y registros de las corridas."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from claim_extraction.experiment import (
    METRIC_COLUMNS,
    TrainingConfig,
    best_configurations,
    cross_validation_summary,
    grid_for,
    load_experiment,
)
from claim_extraction.registry import environment_issue, get_model, load_registry
from claim_extraction.workflow import (
    MANIFEST_NAME,
    _make_training_progress_callback,
    _training_arguments,
    claim_test_use,
    finished_manifest,
    grid_dir,
    grid_results,
    load_predictions,
    remove_checkpoints,
    save_predictions,
    training_history,
    training_identity,
    write_json,
)


MODEL_IDS = ["hplt_t5_es", "t5gemma2_270m", "mbart50_es", "medical_mt5_large"]


def _frame(name: str) -> pd.DataFrame:
    return pd.DataFrame({"record_id": [name], "source_text": [f"Noticia {name}"], "reference_claims": [[f"Afirmación {name}"]]})


FIXED_SPLIT = {"train": _frame("a"), "validation": _frame("b")}


def test_registry_has_the_four_models_with_fixed_revisions() -> None:
    registry = load_registry()
    assert list(registry) == MODEL_IDS
    assert {spec.base_checkpoint for spec in registry.values()} == {
        "HPLT/hplt_t5_base_3_0_spa_Latn", "google/t5gemma-2-270m-270m", "facebook/mbart-large-50", "HiTZ/Medical-mT5-large",
    }
    assert all(len(spec.revision) == 40 for spec in registry.values())
    # Solo HPLT ejecuta código del repositorio del modelo.
    assert [spec.id for spec in registry.values() if spec.trust_remote_code] == ["hplt_t5_es"]
    # Los cuatro prueban los mismos ajustes.
    assert {tuple(spec.methods) for spec in registry.values()} == {("completo", "lora")}
    with pytest.raises(ValueError, match="desconocido"):
        get_model("otro")


def test_models_share_token_limits_and_beam_search() -> None:
    specs = list(load_registry().values())
    assert {(spec.training["max_source_length"], spec.training["max_target_length"]) for spec in specs} == {(1024, 256)}
    assert {tuple(sorted(spec.generation.items())) for spec in specs} == {(("max_new_tokens", 256), ("num_beams", 4))}


def test_environment_issue_explains_the_other_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata as metadata

    installed = {"transformers": "5.27.1"}

    def version(name: str) -> str:
        if name not in installed:
            raise metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(metadata, "version", version)
    assert [environment_issue(get_model(name)) is None for name in MODEL_IDS] == [False, True, True, True]
    installed["transformers"] = "4.46.1"
    assert [environment_issue(get_model(name)) is None for name in MODEL_IDS] == [True, False, False, False]


def test_grid_sizes_and_effective_batches() -> None:
    experiment = load_experiment()
    grids = {name: grid_for(get_model(name), experiment) for name in MODEL_IDS}
    assert sum(len(grid) for grid in grids.values()) == 48
    assert all(Counter(config.method for config in grid) == {"completo": 6, "lora": 6} for grid in grids.values())
    for name, grid in grids.items():
        micro = get_model(name).training["per_device_batch_size"]
        assert all(config.effective_batch_size % micro == 0 for config in grid)


def test_the_grid_changes_only_with_the_configuration_file() -> None:
    experiment = load_experiment()
    experiment["grid"]["completo"] = {"learning_rate": [2e-5], "effective_batch_size": [8]}
    experiment["grid"]["lora"] |= {"learning_rate": [5e-4], "r": [4]}
    assert [config.config_id for config in grid_for(get_model("mbart50_es"), experiment)] == [
        "completo_lr2e-05_b8", "lora_lr5e-04_b8_r4",
    ]


def test_undecided_values_stay_empty_in_the_configuration() -> None:
    experiment = load_experiment()
    assert experiment["claim_match_threshold"] is None and experiment["length_cutoffs_words"] is None
    assert experiment["quantization"]["app_bits"] is None and experiment["quantization"]["max_similarity_loss"] is None


def test_training_config_round_trip_and_validation() -> None:
    config = TrainingConfig("lora", 3e-4, 8, 16, 32, 0.1)
    assert config.config_id == "lora_lr3e-04_b8_r16"
    assert TrainingConfig(**json.loads(json.dumps(config.to_dict()))) == config
    with pytest.raises(ValueError, match="rango"):
        TrainingConfig("completo", 3e-5, 8, 16)
    with pytest.raises(ValueError, match="desconocido"):
        TrainingConfig("otro", 3e-5, 8)


def test_training_arguments_keep_the_effective_batch_and_protocol() -> None:
    capture = lambda **values: SimpleNamespace(**values)
    common = {"experiment": load_experiment(), "output_dir": Path("x"), "seed": 1, "use_cpu": True}
    spec = get_model("mbart50_es")
    plain = _training_arguments(capture, spec=spec, config=TrainingConfig("completo", 3e-5, 8), bf16=False, **common)
    assert plain.per_device_train_batch_size * plain.gradient_accumulation_steps == 8
    assert plain.num_train_epochs == 20 and plain.metric_for_best_model == "eval_loss" and plain.load_best_model_at_end
    assert not hasattr(plain, "bf16") and not hasattr(plain, "fp16")
    mixed = _training_arguments(capture, spec=spec, config=TrainingConfig("completo", 3e-5, 8), bf16=True, **common)
    assert mixed.bf16 and not hasattr(mixed, "fp16")  # con fp16, mT5 suele dar NaN
    with pytest.raises(ValueError, match="múltiplo"):
        _training_arguments(capture, spec=spec, config=TrainingConfig("completo", 3e-5, 3), bf16=False, **common)


def test_progress_callback_reports_percent_without_duplicates() -> None:
    reports: list[tuple[int, int, int]] = []
    callback = _make_training_progress_callback(object, reporter=lambda *values: reports.append(values), every_percent=5)
    state = lambda step: SimpleNamespace(global_step=step, max_steps=100, is_local_process_zero=True)
    callback.on_train_begin(None, state(0), None)
    for step in (1, 5, 9, 10, 100):
        callback.on_step_end(None, state(step), None)
    callback.on_train_end(None, state(100), None)
    assert reports == [(0, 0, 100), (5, 5, 100), (10, 10, 100), (100, 100, 100)]


def _finish(runs_dir: Path, model_id: str, config: TrainingConfig, loss: float) -> None:
    spec, experiment = get_model(model_id), load_experiment()
    identity = training_identity(stage="grid", spec=spec, config=config, experiment=experiment, **FIXED_SPLIT)
    write_json(grid_dir(runs_dir, model_id, config) / MANIFEST_NAME, {
        "identity": identity, "model_id": model_id, "model_display_name": spec.display_name, "config_id": config.config_id,
        "best_eval_loss": loss, "best_epoch": 2, "epochs_run": 5, "minutes": 1.0,
    })


def test_grid_results_need_every_combination_and_pick_the_lowest_loss(tmp_path: Path) -> None:
    experiment, specs = load_experiment(), [get_model("mbart50_es"), get_model("medical_mt5_large")]
    mbart, mt5 = (grid_for(spec, experiment) for spec in specs)
    for position, config in enumerate(mbart):
        _finish(tmp_path, "mbart50_es", config, abs(position - 3) + 0.5)
    for config in mt5[:-1]:
        _finish(tmp_path, "medical_mt5_large", config, 0.1)
    grid, missing = grid_results(tmp_path, specs, experiment, **FIXED_SPLIT)
    assert missing == {"medical_mt5_large": [mt5[-1].config_id]}
    assert set(grid["model_id"]) == {"mbart50_es"}
    assert best_configurations(grid)["config"].tolist() == [mbart[3]]
    # El documento también compara la mejor combinación de cada estrategia.
    per_method = best_configurations(grid, per_method=True)
    assert dict(zip(per_method["method"], per_method["config"])) == {"completo": mbart[3], "lora": mbart[6]}


def test_a_finished_run_is_not_reused_with_other_data_or_settings(tmp_path: Path) -> None:
    experiment, spec = load_experiment(), get_model("mbart50_es")
    config = grid_for(spec, experiment)[0]
    _finish(tmp_path, "mbart50_es", config, 0.5)
    directory = grid_dir(tmp_path, "mbart50_es", config)
    common = {"stage": "grid", "spec": spec, "config": config}
    same = training_identity(experiment=experiment, **common, **FIXED_SPLIT)
    assert finished_manifest(directory, same)["best_eval_loss"] == 0.5
    assert finished_manifest(tmp_path / "vacio", same) is None
    other_data = training_identity(experiment=experiment, **common, train=_frame("z"), validation=_frame("b"))
    with pytest.raises(ValueError, match="train_fingerprint"):
        finished_manifest(directory, other_data)
    other_seed = training_identity(experiment={**experiment, "seed": 1}, **common, **FIXED_SPLIT)
    with pytest.raises(ValueError, match="seed"):
        finished_manifest(directory, other_seed)


def _fold_scores(values: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"model_id": name, "model_display_name": name.upper(), "config_id": "c", "fold": fold,
         **dict.fromkeys(METRIC_COLUMNS, 0.9), "meteor": value, "rouge_l_f1": value / 2}
        for name, scores in values.items() for fold, value in enumerate(scores)
    ])


def test_cross_validation_reports_mean_and_sample_deviation() -> None:
    summary = cross_validation_summary(
        _fold_scores({"a": [0.2, 0.4, 0.6], "b": [0.5, 0.5, 0.5]}), folds=3, selection_metrics=["meteor", "rouge_l_f1"]
    ).set_index("model_id")
    assert summary.loc["a", "meteor_media"] == pytest.approx(0.4) and summary.loc["a", "meteor_de"] == pytest.approx(0.2)
    assert summary.loc["b", "puntaje_seleccion"] == pytest.approx(0.375)
    assert summary["elegido"].to_dict() == {"a": False, "b": True}


def test_cross_validation_includes_claim_metrics_only_when_present() -> None:
    scores = _fold_scores({"a": [0.2, 0.4, 0.6]})
    options = {"folds": 3, "selection_metrics": ["meteor"]}
    assert "f1_afirmaciones_media" not in cross_validation_summary(scores, **options)
    summary = cross_validation_summary(scores.assign(f1_afirmaciones=[0.1, 0.2, 0.3]), **options)
    assert summary["f1_afirmaciones_media"].tolist() == [pytest.approx(0.2)]


def test_cross_validation_rejects_incomplete_folds() -> None:
    scores = _fold_scores({"a": [0.2, 0.4, 0.6]})
    with pytest.raises(ValueError, match="folds"):
        cross_validation_summary(scores.head(2), folds=3, selection_metrics=["meteor"])
    with pytest.raises(ValueError, match="folds"):
        cross_validation_summary(pd.concat([scores, scores.head(1)]), folds=3, selection_metrics=["meteor"])


def test_only_one_model_and_its_quantized_versions_can_use_test(tmp_path: Path) -> None:
    register, chosen = tmp_path / "uso_de_test.json", {"model_id": "a", "config": {"lr": 1}}
    with pytest.raises(RuntimeError, match="antes"):
        claim_test_use(register, chosen, "8bits")
    for version in ("original", "original", "8bits", "4bits", "8bits"):
        claim_test_use(register, chosen, version)
    assert json.loads(register.read_text(encoding="utf-8"))["versiones"] == ["original", "8bits", "4bits"]
    for other in ({"model_id": "b", "config": {"lr": 1}}, {"model_id": "a", "config": {"lr": 2}}):
        for version in ("original", "8bits"):
            with pytest.raises(RuntimeError, match="Test ya se usó"):
                claim_test_use(register, other, version)
    with pytest.raises(ValueError, match="desconocida"):
        claim_test_use(register, chosen, "2bits")


def test_predictions_round_trip_keeps_empty_outputs(tmp_path: Path) -> None:
    predictions = pd.DataFrame({"record_id": ["001", "002"], "salida": ["Una. || Dos.", ""], "claims": [["Una.", "Dos."], []]})
    save_predictions(predictions, tmp_path / "salida" / "predictions.csv")
    pd.testing.assert_frame_equal(load_predictions(tmp_path / "salida" / "predictions.csv"), predictions, check_dtype=False)
    assert [path.name for path in (tmp_path / "salida").iterdir()] == ["predictions.csv"]


def test_cleaning_a_run_keeps_history_and_manifest(tmp_path: Path) -> None:
    for name in ("checkpoint-10", "checkpoint-20", "best"):
        (tmp_path / name).mkdir()
    write_json(tmp_path / "trainer_state.json", {"log_history": [{"epoch": 1.0, "eval_loss": 1.0}]})
    write_json(tmp_path / MANIFEST_NAME, {})
    remove_checkpoints(tmp_path, keep_best=True)
    assert (tmp_path / "best").is_dir() and not (tmp_path / "checkpoint-10").exists()
    remove_checkpoints(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["trainer_state.json", MANIFEST_NAME]
    assert training_history(tmp_path)["log_history"]
    with pytest.raises(FileNotFoundError):
        training_history(tmp_path / "vacio")

