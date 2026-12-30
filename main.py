"""Built to Protect: local orchestration for the unchanged scientific pipeline.

Default action checks the environment only. Full analysis is intentionally opt-in.
The publication replay uses the frozen approved sources, not newly fitted models.
"""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_MANIFEST = ROOT / "source_sha256.json"
APPROVED_HTML = "a20750d6191c2adb554c47ef611ee615e6e077a92ba90b1fe9a68c1680d42fa9"
APPROVED_SEAL = "f295eacaac22ca83f7fffcc114d3096ec2d64e85d090e3ee658491966ac139ef"
ASSETS = ROOT / "code" / "src" / "submission" / "v5_assets"
STAGES = (
    "cohort",
    "combine-integrated",
    "nfl-profiles",
    "translation",
    "direct-targets",
    "combine-effectiveness",
    "predictive-models",
    "predictive-evaluation",
    "predictive-robustness",
)
REQUIRED = (
    "combine_results.csv", "combine_tracking.csv",
    "game_tracking_2023.csv", "game_tracking_2024.csv",
    "game_tracking_2025.csv", "games.csv", "player_career_successes.csv",
    "player_play.csv", "players.csv",
)
FIGURES = (
    "F01_two_first_seconds.png", "F02_movement_pressure.png",
    "F03_three_drills.png", "F04_combine_to_nfl.png",
    "F05_scouting_review.png", "F06_position_demands.png",
    "F07_APP_position_protocol.png",
)
MEDIA = ("F01_Joe_Alt_replay.gif", "F01_Joe_Alt_replay.mp4",
         "F07_APP_position_demo.mp4")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_sources():
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    missing_evidence = []
    checked = 0
    for name, expected in manifest.items():
        file = ROOT / name
        if not file.is_file() and name.startswith("approved_evidence/"):
            missing_evidence.append(name)
            continue
        if not file.is_file() or digest(file) != expected:
            raise RuntimeError(f"Source/evidence mismatch: {name}")
        checked += 1
    print(f"PASS: {checked} registered source/evidence files checked.")
    if missing_evidence:
        print(f"Optional private approved evidence missing: {len(missing_evidence)} file(s).")
    return not missing_evidence


def check_environment(data):
    missing = [name for name in REQUIRED
               if not (data / name).is_file() or not (data / name).stat().st_size]
    if missing:
        raise RuntimeError("Missing official data: " + ", ".join(missing))
    print(f"PASS: all {len(REQUIRED)} competition inputs available.")
    expected = {}
    for line in (ROOT / "code" / "requirements.txt").read_text().splitlines():
        if "==" in line and not line.startswith("#"):
            name, value = line.split("==", 1)
            expected[name] = value
    mismatches = []
    print(f"Python: {sys.version.split()[0]}")
    for name, want in expected.items():
        try:
            have = version(name)
        except PackageNotFoundError:
            have = "missing"
        if have != want:
            mismatches.append(f"{name}: {have} (expected {want})")
    if mismatches:
        raise RuntimeError("Dependency differences:\n" + "\n".join(mismatches)
                           + "\nInstall code/requirements.txt in a dedicated environment.")
    print(f"PASS: all {len(expected)} required dependency versions match.")


def check_publication():
    seal = ASSETS / "v5_manifest.json"
    if not seal.is_file() or digest(seal) != APPROVED_SEAL:
        raise RuntimeError("The private approved publication source bundle is missing or changed.")
    print("PASS: approved publication source manifest.")


def run_stage(stage, data, outputs):
    print(f"\n=== {stage} ===", flush=True)
    command = [sys.executable, "-u", str(ROOT / "code" / "main.py"),
               "--stage", stage, "--data-dir", str(data),
               "--output-dir", str(outputs), "--skip-reference"]
    subprocess.run(command, cwd=ROOT, check=True)


def support_check(data, outputs):
    subprocess.run([sys.executable, "-u", str(ROOT / "code" / "verify_supporting.py"),
                    str(outputs), str(data), str(ROOT / "approved_evidence")],
                   cwd=ROOT / "code", check=True)


def copy_verified(src, dst):
    if dst.exists():
        if digest(dst) != digest(src):
            raise RuntimeError(f"Refusing to overwrite different publication file: {dst.name}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if digest(src) != digest(dst):
        raise RuntimeError(f"Publication copy differs: {dst.name}")


def publication():
    check_publication()
    target = ROOT / "submission" / "replay"
    rendered = target / "Built_to_Protect_V5.html"
    subprocess.run([sys.executable, str(ASSETS / "assemble_v5.py"),
                    "--output", str(rendered)], cwd=ROOT, check=True)
    if digest(rendered) != APPROVED_HTML:
        raise RuntimeError("Approved HTML fingerprint differs.")
    manifest = json.loads((ASSETS / "v5_manifest.json").read_text(encoding="utf-8"))
    for folder, names in (("figures", FIGURES), ("media", MEDIA)):
        for name in names:
            relative = f"assets/{folder}/{name}"
            source = ASSETS / relative
            if digest(source) != manifest["inputs_sha256"][relative]:
                raise RuntimeError(f"Approved asset differs: {relative}")
            copy_verified(source, target / folder / name)
    # Supplemental F05b is a separately approved production export.
    supplemental = ROOT / "submission" / "approved_v5_exports"
    supplemental_manifest = supplemental / "submission_manifest_16_exports.json"
    if supplemental_manifest.is_file():
        expected = json.loads(supplemental_manifest.read_text(encoding="utf-8"))
        source = supplemental / "F05b_player_comparison.png"
        if not source.is_file() or digest(source) != expected["output_sha256"][source.name]:
            raise RuntimeError("Supplemental F05b export differs from its manifest.")
        copy_verified(source, target / "figures" / source.name)
        print("PASS: verified supplemental F05b export.")
    else:
        print("Optional supplemental F05b export not attached.")
    print("PASS: byte-identical approved HTML and verified frozen publication assets.")
    print("Publication replay is private; it is not a new rendering of fitted empirical models.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "analysis", "supporting", "publication", "all"),
                        default="check")
    parser.add_argument("--data-dir", type=Path,
                        default=Path(os.getenv("BDB_DATA_DIR", ROOT / "data" / "competition")))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "pipeline")
    parser.add_argument("--start-at", choices=STAGES,
                        help="Resume analysis from the named stage using existing verified prior artifacts.")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    output = args.output_dir.resolve()
    if args.start_at and args.mode not in ("analysis", "all"):
        parser.error("--start-at requires --mode analysis or all.")
    evidence_ready = verify_sources()
    if args.mode != "publication":
        check_environment(data)
    if args.mode in ("publication", "all"):
        check_publication()
    if args.mode in ("supporting", "all") and not evidence_ready:
        raise RuntimeError("The four approved aggregate evidence tables are required for this mode.")
    if args.mode == "check":
        if (ASSETS / "v5_manifest.json").is_file():
            check_publication()
        else:
            print("Optional private publication assets not attached.")
        print("Preflight complete. No research or publication was executed.")
        return
    if args.mode in ("analysis", "all"):
        start = STAGES.index(args.start_at) if args.start_at else 0
        if args.start_at:
            print("Resuming from existing upstream files; original stage checks remain active.")
        for stage in STAGES[start:]:
            run_stage(stage, data, output)
        if evidence_ready:
            support_check(data, output)
        else:
            print("Approved aggregate window evidence not attached; supporting parity checks skipped.")
        print("PASS: principal empirical execution path. Historical row-level parity was not checked.")
    if args.mode == "supporting":
        support_check(data, output)
    if args.mode in ("publication", "all"):
        publication()


if __name__ == "__main__":
    main()
