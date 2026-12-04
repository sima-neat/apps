"""Serve the vision-language model this example describes its tracks with.

Run it before main.py and leave it running. It holds the model in its own process because Core
refuses a second MLA handle, so the detector and the VLM cannot share one (#805).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyneat

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config
from sima_examples.stop_signals import stop_on_signals

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
STOP_POLL_SECONDS = 1.0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def server_options(config: Config) -> pyneat.GenAIServerOptions:
    options = pyneat.GenAIServerOptions()
    options.host = config.string("app.vlm.host")
    options.port = config.integer("app.vlm.port")
    return options


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    model_dir = Path(config.string("app.vlm.model_dir"))
    if not model_dir.is_dir():
        raise ValueError(f"app.vlm.model_dir is not a directory: {model_dir}")

    server = pyneat.GenAIServer(server_options(config))
    served = server.add_model(model_dir, config.string("app.vlm.model"))
    stop = stop_on_signals()
    server.start()
    print(
        f"model={served} "
        f"serving=http://{config.string('app.vlm.host')}:{config.integer('app.vlm.port')}",
        flush=True,
    )
    try:
        while not stop.wait(STOP_POLL_SECONDS):
            pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
