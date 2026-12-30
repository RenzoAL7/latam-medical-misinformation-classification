"""Tamaño, memoria y tiempo por noticia de un modelo ya ajustado, con o sin GPU.

Uso, por ejemplo en el equipo de la aplicación (sin GPU):

  python -m claim_extraction.performance cuantizar --modelo mbart50_es \\
      --checkpoint final/best --bits 8 --destino final/8bits_cpu --dispositivo cpu
  python -m claim_extraction.performance medir --modelo mbart50_es \\
      --checkpoint final/8bits_cpu --noticias noticias.csv --dispositivo cpu --salida medicion.json

Mide una versión por proceso: sin GPU, la memoria es la del proceso completo. El CSV
necesita ``source_text`` o ``title`` y ``body``. El resultado no guarda textos ni
calcula similitud. Para otro formato, como CTranslate2, sirve ``measure_generation``.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

from .data import read_table
from .experiment import load_experiment
from .models import QUANTIZED_VERSIONS, quantize_checkpoint
from .registry import ModelSpec, environment_issue, get_model
from .text import input_for_model, split_claims
from .workflow import available_device, load_generator, write_json


_MEGABYTE = 1_000_000
_WEIGHT_PATTERNS = ("*.safetensors", "*.bin")


def weights_size_mb(checkpoint: str | Path) -> float:
    """Tamaño en disco de los pesos, sin contar el tokenizador."""
    files = {path for pattern in _WEIGHT_PATTERNS for path in Path(checkpoint).glob(pattern)}
    if not files:
        raise FileNotFoundError(f"No hay pesos en {checkpoint}.")
    return sum(path.stat().st_size for path in files) / _MEGABYTE


class PeakMemory:
    """Memoria máxima mientras dura el bloque: la de la GPU CUDA o, sin ella, la RAM del proceso."""

    def __init__(self, device: str, *, interval: float = 0.02) -> None:
        self.source = "GPU" if device == "cuda" else "RAM del proceso"
        self.megabytes = 0.0
        self._interval = interval
        self._stop = threading.Event()

    def _watch(self) -> None:
        import psutil

        process = psutil.Process()
        while True:
            self.megabytes = max(self.megabytes, process.memory_info().rss / _MEGABYTE)
            if self._stop.wait(self._interval):
                return

    def __enter__(self) -> PeakMemory:
        if self.source == "GPU":
            import torch

            torch.cuda.reset_peak_memory_stats()
        else:
            self._thread = threading.Thread(target=self._watch, daemon=True)
            self._thread.start()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        if self.source == "GPU":
            import torch

            self.megabytes = torch.cuda.max_memory_allocated() / _MEGABYTE
        else:
            self._stop.set()
            self._thread.join()


def measure_generation(
    generate: Callable[[str], object], texts: Sequence[str], *, repetitions: int, device: str
) -> dict[str, Any]:
    """Mide un modelo ya cargado, noticia por noticia.

    ``generate`` recibe el texto de una noticia y devuelve sus afirmaciones. La
    primera noticia se procesa antes una vez, sin contarla, porque la primera
    llamada suele tardar más. La mediana y el percentil 95 salen de todas las
    mediciones: noticias por repeticiones.
    """
    import numpy as np

    if not texts:
        raise ValueError("No hay noticias para medir.")
    if repetitions < 1:
        raise ValueError("Se necesita al menos una repetición.")
    generate(texts[0])
    seconds = []
    with PeakMemory(device) as memory:
        for _ in range(repetitions):
            for text in texts:
                started = time.perf_counter()
                generate(text)
                seconds.append(time.perf_counter() - started)
    median, p95 = np.percentile(seconds, [50, 95])
    return {
        "dispositivo": device,
        "noticias": len(texts),
        "repeticiones": repetitions,
        "memoria_max_mb": round(memory.megabytes, 1),
        "memoria_medida": memory.source,
        "segundos_mediana": float(median),
        "segundos_p95": float(p95),
    }


def measure_checkpoint(
    *,
    spec: ModelSpec,
    checkpoint: str | Path,
    texts: Sequence[str],
    repetitions: int,
    device: str | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Mide un checkpoint original o cuantizado. El tiempo no incluye cargar el modelo."""
    device = device or available_device()
    size = weights_size_mb(checkpoint)
    generate = load_generator(spec=spec, checkpoint=checkpoint, device=device, cache_dir=cache_dir)
    result = measure_generation(
        lambda text: split_claims(generate([text])[0]), texts, repetitions=repetitions, device=device
    )
    return {"tamano_mb": round(size, 1), **result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m claim_extraction.performance", description=__doc__.split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    quantize = commands.add_parser("cuantizar", help="guarda una versión de 8 o 4 bits con bitsandbytes")
    quantize.add_argument("--bits", type=int, choices=sorted(QUANTIZED_VERSIONS.values()), required=True)
    quantize.add_argument("--destino", type=Path, required=True)
    measure = commands.add_parser("medir", help="mide tamaño, memoria y tiempo por noticia")
    measure.add_argument("--noticias", type=Path, required=True, help="CSV con source_text o con title y body")
    measure.add_argument("--repeticiones", type=int, default=load_experiment()["quantization"]["timing_repetitions"])
    measure.add_argument("--salida", type=Path, help="JSON donde se guarda la medición")
    for command in (quantize, measure):
        command.add_argument("--modelo", required=True, help="id de configs/models.json")
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--dispositivo", choices=("cpu", "cuda", "mps"), default=available_device())
    arguments = parser.parse_args(argv)

    spec = get_model(arguments.modelo)
    issue = environment_issue(spec)
    if issue is not None:
        parser.error(f"{spec.display_name} {issue}.")
    if arguments.command == "cuantizar":
        target = quantize_checkpoint(
            spec, arguments.checkpoint, arguments.destino, bits=arguments.bits, device=arguments.dispositivo
        )
        print(f"Guardado en {target}: {weights_size_mb(target):.1f} MB")
        return 0
    texts = [input_for_model(row) for row in read_table(arguments.noticias).to_dict(orient="records")]
    result = {
        "modelo": spec.id,
        "checkpoint": arguments.checkpoint.name,
        **measure_checkpoint(
            spec=spec, checkpoint=arguments.checkpoint, texts=texts,
            repetitions=arguments.repeticiones, device=arguments.dispositivo,
        ),
    }
    if arguments.salida:
        write_json(arguments.salida, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
