"""Start, wait for, and stop one example on the DevKit, with the config configure.py wrote."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from bundle import BUNDLE, RUN_CONFIG, Example, UsageError, run_main

# bash outlives the program to record its exit code. The trap keeps bash alive when stop
# signals the whole process group, and the program still gets the signal's default handling.
WRAPPER = 'trap : TERM INT; "$@"; echo "$?" > "$0"'
STOP_SECONDS = 20


def command_for(example: Example, language: str, python: str, config: str) -> list[str]:
    config_path = str((example.config_dir / config).relative_to(BUNDLE))
    if language == "cpp":
        binary = example.dir / "src/cpp/pre-built" / example.name
        if not binary.is_file():
            raise UsageError(f"{binary} is missing. Run apps-build's scripts/build.sh first.")
        # Without stdbuf, the output stays in the program's buffer until it exits.
        program = ["stdbuf", "-oL", "-eL", f"./{binary.relative_to(BUNDLE)}"]
    else:
        main_py = example.dir / "src/python/main.py"
        interpreter = Path(python).expanduser()
        for path in (main_py, interpreter):
            if not path.is_file():
                raise UsageError(f"{path} is missing")
        program = [str(interpreter), "-u", str(main_py.relative_to(BUNDLE))]
    return [*program, "--config", config_path]


def start_ticks(pid: int) -> str | None:
    """The process's start time, which tells it from a later process with the same PID."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rpartition(")")[2].split()
    except OSError:
        return None
    return None if fields[0] == "Z" else fields[19]


def read_state(example: Example) -> dict[str, Any]:
    path = example.state_dir / "run.json"
    if not path.is_file():
        raise UsageError(f"run.py has not started {example.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def running(state: dict[str, Any]) -> bool:
    return start_ticks(state["pid"]) == state["start_ticks"]


def exit_code(state: dict[str, Any]) -> int | None:
    path = Path(state["exit_file"])
    return int(path.read_text(encoding="utf-8")) if path.is_file() else None


def start(
    example: Example, language: str, python: str, config: str = RUN_CONFIG
) -> dict[str, Any]:
    if (example.state_dir / "run.json").is_file() and running(read_state(example)):
        raise UsageError(f"{example.name} already runs. Stop it with: run.py stop {example.name}")
    if not (example.config_dir / config).is_file():
        raise UsageError(f"{example.config_dir / config} is missing. Run configure.py first.")
    command = command_for(example, language, python, config)
    example.state_dir.mkdir(parents=True, exist_ok=True)
    log, exit_file = example.state_dir / "run.log", example.state_dir / "exit"
    exit_file.unlink(missing_ok=True)
    started = time.time()
    with log.open("wb") as output:
        process = subprocess.Popen(
            ["bash", "-c", WRAPPER, str(exit_file), *command],
            cwd=BUNDLE,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    state = {
        "pid": process.pid,
        "start_ticks": start_ticks(process.pid),
        "started": started,
        "command": command,
        "config": config,
        "log": str(log),
        "exit_file": str(exit_file),
    }
    (example.state_dir / "run.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def wait(state: dict[str, Any], seconds: float) -> bool:
    """Wait up to `seconds` for the run to end. True when it ended."""
    end = time.monotonic() + seconds
    while running(state):
        if time.monotonic() >= end:
            return False
        time.sleep(0.2)
    return True


def stop(state: dict[str, Any]) -> bool:
    """Ask the run to end as Ctrl-C does. False when it still runs after STOP_SECONDS."""
    if running(state):
        os.killpg(state["pid"], signal.SIGTERM)
    return wait(state, STOP_SECONDS)


def print_log(state: dict[str, Any], lines: int = 25) -> None:
    text = Path(state["log"]).read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"--- {state['log']}, last {min(lines, len(text))} of {len(text)} lines")
    print("\n".join(text[-lines:]))
    print("---")


def report_end(state: dict[str, Any]) -> int:
    print_log(state)
    code = exit_code(state)
    print("ended without an exit code: it was killed" if code is None else f"exit code {code}")
    return 0 if code == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action, text in (
        ("start", "start the example in the background and check that it stays up"),
        ("wait", "wait for an example that ends by itself"),
        ("status", "print whether it runs, and the end of its log"),
        ("stop", "stop it as Ctrl-C does, and print the end of its log"),
    ):
        sub = actions.add_parser(action, help=text)
        sub.add_argument("example", help="example folder name")
        if action == "start":
            sub.add_argument("--language", choices=("cpp", "python"), default="cpp")
            sub.add_argument("--python", default="~/pyneat/bin/python3", help="interpreter")
            sub.add_argument("--settle", type=float, default=10, help="seconds to watch (10)")
        if action == "wait":
            sub.add_argument("--timeout", type=float, default=600, help="seconds (600)")
    args = parser.parse_args()
    example = Example(args.example)

    if args.action == "start":
        state = start(example, args.language, args.python)
        print(f"started {' '.join(state['command'])}")
        if wait(state, args.settle):
            return report_end(state)
        print_log(state)
        print(f"running, PID {state['pid']}")
        return 0

    state = read_state(example)
    if args.action == "wait" and not wait(state, args.timeout):
        print_log(state)
        print(f"ERROR: still running after {args.timeout:g} s")
        return 1
    if args.action == "stop" and not stop(state):
        print_log(state)
        print(f"ERROR: PID {state['pid']} still runs {STOP_SECONDS} s after SIGTERM")
        return 1
    if args.action == "status" and running(state):
        print_log(state)
        print(f"running, PID {state['pid']}")
        return 0
    return report_end(state)


if __name__ == "__main__":
    run_main(main)
