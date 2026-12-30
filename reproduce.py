"""Optional reproduction of principal empirical results on official competition data.

The research modules are unchanged. This orchestration layer uses a temporary
project, does not publish data, and does not regenerate the historical HTML.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SOURCE_MANIFEST = HERE / "source_sha256.json"
REQUIRED = (
    "combine_results.csv", "combine_tracking.csv", "game_tracking_2023.csv",
    "game_tracking_2024.csv", "game_tracking_2025.csv", "games.csv",
    "player_career_successes.csv", "player_play.csv", "players.csv",
)
FIRST = {
    "cohort": "Cohort construction",
    "combine-integrated": "Combine movement",
    "nfl-profiles": "NFL movement and player profiles",
    "translation": "Combine-to-NFL movement translation",
}
SECOND = {
    "direct-targets": "Retrospective target construction",
    "combine-effectiveness": "Direct effectiveness associations",
    "predictive-models": "Draft-class holdout modeling",
    "predictive-evaluation": "Predictive evaluation",
    "predictive-robustness": "Predictive sensitivity",
}
NUMERIC = ("numpy==2.4.2", "pandas==3.0.0", "scipy==1.15.3", "scikit-learn==1.7.0")


def verify_bundle(data):
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    for name, expected in manifest.items():
        p = HERE / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Source mismatch: {name}")
    missing = [name for name in REQUIRED
               if not (data / name).is_file() or not (data / name).stat().st_size]
    if missing:
        raise RuntimeError(f"Missing or empty competition inputs: {missing}")
    print(f"Verified {len(manifest)} source/evidence fingerprints and {len(REQUIRED)} competition inputs.", flush=True)


def run_checked(cmd, cwd, env, label, log_path):
    print(f"Running: {label}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(cmd, cwd=cwd, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        # Do not dump tracking data or player-level exports to a public notebook.
        raise RuntimeError(f"{label} failed (exit {result.returncode}). Run privately for diagnostics.")
    print(f"PASS: {label}", flush=True)


def reproduce(data):
    verify_bundle(data)
    with tempfile.TemporaryDirectory(prefix="bdb2027_reproduce_") as tmp:
        root = Path(tmp)
        code = shutil.copytree(HERE / "code", root / "code")
        output = root / "outputs" / "pipeline"
        logs = root / "logs"
        logs.mkdir()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        def run_stage(stage, label, stage_env):
            run_checked([sys.executable, "-u", str(code / "main.py"),
                         "--stage", stage, "--data-dir", str(data),
                         "--output-dir", str(output), "--skip-reference"],
                        root, stage_env, label, logs / f"{stage}.log")

        # Mirrors the verified Kaggle session: initial movement cache uses Kaggle's
        # environment; downstream thresholds/models use original numeric libraries.
        for stage, label in FIRST.items():
            run_stage(stage, label, env)

        numeric_env = root / "numeric_env"
        run_checked([sys.executable, "-m", "pip", "install", "--target",
                     str(numeric_env), "--no-deps", *NUMERIC],
                    root, env, "Isolated numerical dependencies", logs / "dependencies.log")
        pinned = env.copy()
        pinned["PYTHONPATH"] = str(numeric_env) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        for stage, label in SECOND.items():
            run_stage(stage, label, pinned)

        run_checked([sys.executable, "-u", str(code / "verify_supporting.py"),
                     str(output), str(data), str(HERE / "approved_evidence")],
                    code, pinned, "Window sensitivity and positional demand checks",
                    logs / "supporting.log")
        print("Verified primary checkpoints. Historical row-level parity was not checked.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Execute the full principal empirical replay.")
    args = parser.parse_args()
    if args.run:
        reproduce(args.data_dir.resolve())
    else:
        verify_bundle(args.data_dir.resolve())


if __name__ == "__main__":
    main()
