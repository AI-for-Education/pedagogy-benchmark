"""Keep a multilingual benchmark queue alive and restart stalled workers.

This wrapper does not change benchmark logic. It runs one language at a time,
relies on the benchmark's category caches for resumption, and restarts the
current language if the child exits unsuccessfully or emits no output for the
configured stall timeout.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_pedagogy_benchmark_multilingual.py"
OUTPUT = ROOT / "data" / "results" / "figures" / "translation_experiment_mo" / "evaluation_results"
LOG_DIR = OUTPUT / "supervisor_logs"


def stop_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_language(language: str, models_config: str, stall_minutes: int) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{language}_{models_config}.log"
    command = [
        sys.executable,
        str(RUNNER),
        "--language",
        language,
        "--benchmark",
        "cdpk",
        "--models-config",
        models_config,
        "--output-folder",
        str(OUTPUT),
    ]

    while True:
        with log_path.open("ab", buffering=0) as log:
            log.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] starting {language}\n".encode())
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            last_size = log_path.stat().st_size
            last_activity = time.monotonic()

            while process.poll() is None:
                time.sleep(30)
                size = log_path.stat().st_size
                if size != last_size:
                    last_size = size
                    last_activity = time.monotonic()
                elif time.monotonic() - last_activity > stall_minutes * 60:
                    log.write(
                        f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                        f"no output for {stall_minutes} minutes; restarting\n".encode()
                    )
                    stop_process(process)
                    break

            return_code = process.poll()
            if return_code == 0:
                log.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] completed {language}\n".encode())
                return
            log.write(
                f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"worker exited with {return_code}; retrying in 30 seconds\n".encode()
            )
        time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", required=True)
    parser.add_argument("--models-config", default="translation_experiment_mo_gemini")
    parser.add_argument("--stall-minutes", type=int, default=20)
    args = parser.parse_args()

    for language in args.languages:
        run_language(language, args.models_config, args.stall_minutes)


if __name__ == "__main__":
    main()
