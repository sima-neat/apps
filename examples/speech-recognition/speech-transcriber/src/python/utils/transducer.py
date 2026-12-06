"""Greedy transducer decoding on the CPU with the package's INT8 predictor and joiner.

Nemotron uses RNN-T: each encoder row yields tokens until the joiner picks blank. Parakeet uses
TDT: the joiner also picks how many rows to advance, which can run past one window into the next.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# ONNX Runtime threads of one predictor or joiner call; both run once per token or row.
CPU_THREADS = 2


def cpu_session(path: Path) -> Any:
    # Imported here, so the Whisper route runs without ONNX Runtime.
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class RnntGreedyDecoder:
    """Greedy RNN-T decoding of one recording. Call decode_rows() with each call's new rows."""

    def __init__(self, predictor: Any, joiner: Any, tokenizer: Any, runtime: dict) -> None:
        self.predictor, self.joiner, self.tokenizer = predictor, joiner, tokenizer
        self.blank_token_id = runtime["blank_token_id"]
        self.max_symbols_per_step = runtime["max_symbols_per_step"]
        state_shape = runtime.get("predictor_state_shape") or [
            runtime["decoder_layers"],
            1,
            runtime["decoder_hidden_size"],
        ]
        self.hidden = np.zeros(state_shape, np.float32)
        self.cell = self.hidden.copy()
        self.tokens: list[int] = []
        self.predict(self.blank_token_id)

    @classmethod
    def from_package(cls, package: Path, runtime: dict) -> RnntGreedyDecoder:
        """The decoder with the predictor, joiner, and tokenizer of the package folder."""
        from tokenizers import Tokenizer

        return cls(
            cpu_session(package / "predictor_cpu_int8.onnx"),
            cpu_session(package / "joiner_cpu_int8.onnx"),
            Tokenizer.from_file(str(package / "tokenizer.json")),
            runtime,
        )

    def predict(self, token: int) -> None:
        self.prediction, self.hidden, self.cell = self.predictor.run(
            None, {"token": np.array([[token]], np.int64), "hidden": self.hidden, "cell": self.cell}
        )

    def joint(self, row: np.ndarray) -> list[np.ndarray]:
        return self.joiner.run(None, {"encoder_frame": row, "predictor_output": self.prediction})

    def decode_rows(self, encoded: np.ndarray) -> str:
        """Decode (1, rows, size) encoder rows and return the text so far."""
        for row in range(encoded.shape[1]):
            for _ in range(self.max_symbols_per_step):
                token = int(self.joint(encoded[:, row : row + 1])[0].argmax())
                if token == self.blank_token_id:
                    break
                self.tokens.append(token)
                self.predict(token)
        return self.text()

    def text(self) -> str:
        return self.tokenizer.decode(self.tokens, skip_special_tokens=True)


class TdtGreedyDecoder(RnntGreedyDecoder):
    """Greedy token-and-duration decoding. The joiner's second output picks the rows to advance,
    0 to 4, and an advance past the last row carries into the next call."""

    def __init__(self, predictor: Any, joiner: Any, tokenizer: Any, runtime: dict) -> None:
        super().__init__(predictor, joiner, tokenizer, runtime)
        self.skip_rows = 0

    def decode_rows(self, encoded: np.ndarray) -> str:
        row = self.skip_rows
        while row < encoded.shape[1]:
            advance = 1
            for _ in range(self.max_symbols_per_step):
                token_logits, duration_logits = self.joint(encoded[:, row : row + 1])
                token, duration = int(token_logits.argmax()), int(duration_logits.argmax())
                if token != self.blank_token_id:
                    self.tokens.append(token)
                    self.predict(token)
                if duration or token == self.blank_token_id:
                    advance = max(1, duration)
                    break
            row += advance
        self.skip_rows = max(0, row - encoded.shape[1])
        return self.text()
