"""End-to-end tests: each model transcribes the shipped WAV file, printing growing text.

The packages sit under the models folder as the README unpacks them. tests/test-scope.yaml keeps
these tests off in CI, which stages one file per model and lacks onnxruntime and tokenizers;
run them by hand on a DevKit.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
# Where the README puts each model, under the models folder, with its model.id.
MODELS = {
    "parakeet": (
        "parakeet",
        "parakeet_tdt_0_6b_v3/w8a16/model/parakeet_tdt_0_6b_v3_w8a16_mpk.tar.gz",
    ),
    "nemotron": (
        "nemotron",
        "nemotron_3_5_asr_streaming_0_6b/w8a16/model/"
        "nemotron_3_5_asr_streaming_0_6b_w8a16_mpk.tar.gz",
    ),
    "whisper-small": ("whisper", "whisper-small-a16w8"),
    "whisper-medium": ("whisper", "whisper-medium-a16w8"),
    "whisper-large-v3-turbo": ("whisper", "whisper-large-v3-turbo-a16w8"),
}
# Words every model gets right in the sample, away from Whisper's 30 s clip edge.
EXPECTED_WORDS = ("greenland", "iceland", "wildlife sanctuary", "spotted deer")

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("model", sorted(MODELS))
def test_transcribes_the_sample(
    model, models_dir, test_timeout_ms, skip_unless_e2e_ready, e2e_config_writer
):
    model_id, relative_path = MODELS[model]
    model_path = models_dir / relative_path
    skip_unless_e2e_ready(model_path.exists(), f"{model} not found: {model_path}")
    config = e2e_config_writer({"model": {"id": model_id, "path": str(model_path)}})

    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "--config", str(config)],
        capture_output=True,
        text=True,
        timeout=test_timeout_ms / 1000,
        cwd=str(APPS_ROOT),
    )

    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    lines = result.stdout.splitlines()
    assert lines[0].startswith(f"model={model_id} "), result.stdout
    # The runtime may log after the run ends, so the summary need not be the last line.
    done = [index for index, line in enumerate(lines) if line.startswith("transcribed in ")]
    assert done, result.stdout
    texts = lines[1 : done[0]]
    # The text so far grows over the run, one line each time it changes.
    assert len(texts) >= 5, result.stdout
    assert len(texts[-1]) > 2 * len(texts[0]), result.stdout
    transcript = texts[-1].lower()
    missing = [word for word in EXPECTED_WORDS if word not in transcript]
    assert not missing, f"missing {missing} in: {texts[-1]}"
