"""Medición de tiempo y memoria con un generador inventado, sin cargar modelos."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claim_extraction import performance


def test_measurement_skips_the_warm_up_and_counts_every_repetition(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    clock = iter([0, 1, 10, 13, 20, 21, 30, 39])  # duraciones: 1, 3, 1 y 9 segundos
    monkeypatch.setattr(performance.time, "perf_counter", lambda: next(clock))
    result = performance.measure_generation(calls.append, ["a", "b"], repetitions=2, device="cpu")
    assert calls == ["a", "a", "b", "a", "b"]
    assert result["segundos_mediana"] == 2 and result["segundos_p95"] == pytest.approx(8.1)
    assert (result["noticias"], result["repeticiones"], result["memoria_medida"]) == (2, 2, "RAM del proceso")
    assert result["memoria_max_mb"] > 0


def test_measurement_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="noticias"):
        performance.measure_generation(len, [], repetitions=1, device="cpu")
    with pytest.raises(ValueError, match="repetición"):
        performance.measure_generation(len, ["a"], repetitions=0, device="cpu")


def test_weight_size_ignores_the_tokenizer(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_bytes(b"0" * 5000)
    with pytest.raises(FileNotFoundError):
        performance.weights_size_mb(tmp_path)
    for name in ("model-1.safetensors", "model-2.safetensors"):
        (tmp_path / name).write_bytes(b"0" * 1000)
    assert performance.weights_size_mb(tmp_path) == pytest.approx(0.002)


def test_command_measures_a_csv_without_saving_texts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"0" * 1000)
    source, output = tmp_path / "noticias.csv", tmp_path / "medicion.json"
    source.write_text("title,body\nTítulo inventado,Cuerpo inventado.\n", encoding="utf-8")
    seen: list[str] = []
    monkeypatch.setattr(performance, "environment_issue", lambda spec: None)
    monkeypatch.setattr(performance, "load_generator", lambda **options: lambda texts: seen.extend(texts) or ["Una. || Dos."])
    arguments = ["medir", "--modelo", "mbart50_es", "--checkpoint", str(tmp_path), "--noticias", str(source)]
    assert performance.main([*arguments, "--dispositivo", "cpu", "--repeticiones", "1", "--salida", str(output)]) == 0
    assert seen == ["Título inventado\n\nCuerpo inventado."] * 2
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["modelo"] == "mbart50_es" and saved["noticias"] == 1
    assert "inventado" not in output.read_text(encoding="utf-8") + capsys.readouterr().out
