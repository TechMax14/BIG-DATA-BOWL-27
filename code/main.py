"""Run the offensive line analytics pipeline.

Current stages: inventory, cohort, NFL movement/effectiveness/profiles, Combine preparation and integration, direct linkage, predictive validation, and case-study candidates/trajectory inspection/final selection.
"""

import argparse
import sys
from pathlib import Path

from config import (
    COHORT_ANCHORS, DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_REFERENCE_DIR,
    DEFAULT_MOVEMENT_REFERENCE_DIR, DEFAULT_EFFECTIVENESS_REFERENCE_DIR,
    DEFAULT_COMBINE_PREP_REFERENCE_DIR, DEFAULT_DROP_REFERENCE_DIR, DEFAULT_WAVE_REFERENCE_DIR, DEFAULT_MIRROR_REFERENCE_DIR, DEFAULT_INTEGRATION_REFERENCE_DIR,
    PROJECT_ROOT, REQUIRED_FILES, resolve_project_path, DEFAULT_TRANSLATION_REFERENCE_DIR, DEFAULT_DIRECT_EFFECTIVENESS_REFERENCE_DIR, DEFAULT_PREDICTIVE_REFERENCE_DIR,
)


def check_sources(data_dir: Path) -> bool:
    """Check file availability separately from parsing and analytical validation."""
    failures = 0
    total_bytes = 0
    for name in REQUIRED_FILES:
        path = data_dir / name
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Missing file: {path}")
            size = path.stat().st_size
            if size == 0:
                raise ValueError("File is empty")
            total_bytes += size
            print(f"[OK]    {name:<32} {size / 1024**2:>10,.2f} MiB")
        except (OSError, ValueError) as exc:
            failures += 1
            print(f"[ERROR] {name}: {exc}")
    print(f"\nFiles present and nonempty: {len(REQUIRED_FILES) - failures}/{len(REQUIRED_FILES)}")
    print(f"Total source size: {total_bytes / 1024**3:.2f} GiB")
    return failures == 0


def prepare_stage_dir(output_dir: Path, data_dir: Path, reference_dir: Path,
                      subdir: str, extra_references: tuple[Path, ...] = ()) -> Path:
    """Prevent pipeline writes into the original data/research trees."""
    audit_dir = (output_dir / subdir).resolve()
    protected = [
        data_dir, PROJECT_ROOT / "data", PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "code", PROJECT_ROOT / "outputs" / "audit_reports",
        PROJECT_ROOT / "outputs" / "exploration", PROJECT_ROOT / "outputs" / "old",
        PROJECT_ROOT / "outputs" / "processed", reference_dir,
    ]
    protected.extend(extra_references)
    for target in (output_dir.resolve(), audit_dir):
        for original in protected:
            original = original.resolve()
            if target.is_relative_to(original) or original.is_relative_to(target):
                raise ValueError(f"Output path overlaps a protected directory: {original}")
    audit_dir.mkdir(parents=True, exist_ok=True)
    return audit_dir


def run_cohort(data_dir: Path, output_dir: Path, reference_dir: Path,
               skip_reference: bool):
    import pandas as pd
    from src.cohort import build_cohort
    from src.data_validation import compare_reference

    audit_dir = prepare_stage_dir(output_dir, data_dir, reference_dir, "audits")
    full, primary, counts = build_cohort(data_dir)

    print("\nCOHORT PARITY AGAINST ORIGINAL AUDIT")
    summary = []
    for metric, observed in counts.items():
        expected = COHORT_ANCHORS[metric]
        status = "PASS" if observed == expected else "MISMATCH"
        print(f"[{status}] {metric}: {observed:,} (original {expected:,})")
        summary.append({"metric": metric, "reproduced": observed,
                        "original": expected, "status": status})

    names = {"00_ol_eligibility_full.csv": full, "00_ol_primary_cohort.csv": primary}
    checks, differences = [], []
    for name, table in names.items():
        if skip_reference:
            checks.append({"dataset": name, "check": "reference_file",
                           "status": "NOT_CHECKED", "mismatches": None,
                           "detail": "Skipped by --skip-reference"})
        else:
            result, detail = compare_reference(table, reference_dir / name, name)
            checks.extend(result)
            differences.extend(detail)

    parity = pd.DataFrame(checks)
    summary_table = pd.DataFrame(summary)
    mismatch_table = pd.DataFrame(
        differences, columns=["dataset", "nfl_id", "field", "reference", "reproduced"]
    )
    exports = {
        **names,
        "cohort_audit_summary.csv": summary_table,
        "cohort_reference_parity.csv": parity,
        "cohort_reference_differences.csv": mismatch_table,
    }
    # Never follow a pre-existing symlink to a historical file.
    for name in exports:
        if (audit_dir / name).is_symlink():
            raise ValueError(f"Refusing to write through symlink: {audit_dir / name}")
    for name, table in exports.items():
        table.to_csv(audit_dir / name, index=False)

    print("\nREFERENCE FILE CHECKS")
    for name, group in parity.groupby("dataset", sort=False):
        status = ("MISMATCH" if group["status"].eq("MISMATCH").any()
                  else "NOT_CHECKED" if group["status"].eq("NOT_CHECKED").any()
                  else "PASS")
        print(f"[{status}] {name}")
    print(f"\nCohort exports: {audit_dir}")
    ok = not (summary_table["status"].eq("MISMATCH").any()
              or parity["status"].eq("MISMATCH").any())
    if ok:
        print("PASS: audit counts reproduced.")
        if parity["status"].eq("NOT_CHECKED").any():
            print("Historical player-by-player reference check incomplete; see parity CSV.")
        else:
            print("PASS: both original cohort tables match player by player.")
    else:
        print("MISMATCH: inspect the saved summary and differences before proceeding.")
    return ok, primary


def main() -> int:
    parser = argparse.ArgumentParser(description="NFL BDB 2027 OL analytics")
    parser.add_argument("--stage", choices=("inventory", "cohort", "opportunities", "movement", "joint", "effectiveness", "combine-prep", "combine-drop", "combine-wave", "combine-mirror", "combine-integrated", "nfl-profiles", "translation", "direct-targets", "combine-effectiveness", "predictive-prep", "predictive-models", "predictive-evaluation", "predictive-robustness", "case-candidates", "case-inspection", "case-finalize", "case-context", "figures-nfl", "figures-combine", "figures-predictive", "figures-traits", "figures-protocol", "figures-robustness", "figures-story", "submission-v1", "positional-demand", "window-sensitivity-v3", "submission-v3", "submission-v5", "submission-v5-exports"), default="effectiveness")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Source CSV directory (absolute or relative to project root).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Pipeline output directory.")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR,
                        help="Optional original audit CSV directory (parity checks only).")
    parser.add_argument("--movement-reference-dir", type=Path, default=DEFAULT_MOVEMENT_REFERENCE_DIR,
                        help="Optional original NFL movement exports (parity checks only).")
    parser.add_argument("--effectiveness-reference-dir", type=Path,
                        default=DEFAULT_EFFECTIVENESS_REFERENCE_DIR,
                        help="Optional original NFL effectiveness exports (parity checks only).")
    parser.add_argument("--reuse-movement", action="store_true",
                        help="Reuse verified production NFL movement features for effectiveness; do not rescan tracking.")
    parser.add_argument("--drop-reference-dir", type=Path, default=DEFAULT_DROP_REFERENCE_DIR,
                        help="Original Pass Rush Drop exports (parity checks only).")
    parser.add_argument("--wave-reference-dir", type=Path, default=DEFAULT_WAVE_REFERENCE_DIR,
                        help="Original Five-Yard Wave exports (parity checks only).")
    parser.add_argument("--mirror-reference-dir", type=Path, default=DEFAULT_MIRROR_REFERENCE_DIR,
                        help="Original PassPro Mirror exports (parity checks only).")
    parser.add_argument("--integration-reference-dir", type=Path, default=DEFAULT_INTEGRATION_REFERENCE_DIR,
                        help="Original integrated Combine exports (parity checks only).")
    parser.add_argument("--translation-reference-dir", type=Path, default=DEFAULT_TRANSLATION_REFERENCE_DIR,
                        help="Original Combine-to-NFL movement translation exports (parity only).")
    parser.add_argument("--direct-effectiveness-reference-dir", type=Path, default=DEFAULT_DIRECT_EFFECTIVENESS_REFERENCE_DIR,
                        help="Original direct Combine-to-NFL effectiveness exports (parity only).")
    parser.add_argument("--predictive-reference-dir", type=Path, default=DEFAULT_PREDICTIVE_REFERENCE_DIR,
                        help="Original predictive evaluation exports (parity only).")
    parser.add_argument("--compare-prepared-pickles", action="store_true",
                        help="Opt in to reading your own trusted, locally generated original Combine preparation pickles for parity only.")
    parser.add_argument("--skip-reference", action="store_true",
                        help="Do not read historical research exports (e.g. a clean Kaggle run).")
    args = parser.parse_args()
    data_dir = resolve_project_path(args.data_dir)
    output_dir = resolve_project_path(args.output_dir)
    reference_dir = resolve_project_path(args.reference_dir)
    movement_reference = resolve_project_path(args.movement_reference_dir)
    effectiveness_reference = resolve_project_path(args.effectiveness_reference_dir)
    prep_reference = DEFAULT_COMBINE_PREP_REFERENCE_DIR.resolve()
    drop_reference = resolve_project_path(args.drop_reference_dir)
    wave_reference = resolve_project_path(args.wave_reference_dir)
    mirror_reference = resolve_project_path(args.mirror_reference_dir)
    integration_reference = resolve_project_path(args.integration_reference_dir)
    translation_reference = resolve_project_path(args.translation_reference_dir)
    direct_reference = resolve_project_path(args.direct_effectiveness_reference_dir)
    predictive_reference = resolve_project_path(args.predictive_reference_dir)
    extra_refs = (predictive_reference, direct_reference, movement_reference, effectiveness_reference, prep_reference, drop_reference, wave_reference, mirror_reference, integration_reference, translation_reference)
    if args.compare_prepared_pickles and (args.stage not in ("combine-prep", "combine-drop", "combine-wave", "combine-mirror", "combine-integrated") or args.skip_reference):
        parser.error("--compare-prepared-pickles requires a Combine stage without --skip-reference.")
    if args.reuse_movement and args.stage not in ("joint", "effectiveness"):
        parser.error("--reuse-movement is for --stage joint or --stage effectiveness.")

    # Stage 16 supplemental publication graphics; preserve V5 byte-for-byte.
    if args.stage == "submission-v5-exports":
        try:
            from src.submission.f05b_export import run_export, SUBDIR, validate_target
            validate_target(output_dir, output_dir / SUBDIR)
            target = prepare_stage_dir(output_dir, data_dir, reference_dir, SUBDIR,
                                       extra_refs + (PROJECT_ROOT / "outputs" / "research",))
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 16 supplemental: F05b static export")
            return 0 if run_export(output_dir, target) else 1
        except (OSError, ValueError, KeyError, ImportError) as exc:
            print(f"FAILED: {exc}")
            return 1

    # Stage 16: frozen V5 editorial publication; never rebuild upstream.
    if args.stage == "submission-v5":
        try:
            from src.submission.v5_stages import run_submission_v5, SUBMISSION_DIR, validate_target
            validate_target(output_dir, output_dir / SUBMISSION_DIR)
            target = prepare_stage_dir(output_dir, data_dir, reference_dir, SUBMISSION_DIR,
                                       extra_refs + (PROJECT_ROOT / "outputs" / "research",))
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 16: approved V5 publication assembly")
            return 0 if run_submission_v5(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError, ImportError) as exc:
            print(f"FAILED: {exc}")
            return 1

    # Publication replay uses verified stage artifacts only.
    if args.stage in ("window-sensitivity-v3", "submission-v3"):
        try:
            from src.submission.v3_stages import run_window, run_submission_v3, WINDOW_DIR, SUBMISSION_DIR
            replay = args.stage == "window-sensitivity-v3"
            target = prepare_stage_dir(output_dir, data_dir, reference_dir, WINDOW_DIR if replay else SUBMISSION_DIR, extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 12A: approved window sensitivity replay" if replay else "Stage 12B: approved V3 publication assembly")
            return 0 if (run_window if replay else run_submission_v3)(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    if args.stage == "positional-demand":
        try:
            from src.analysis.positional_demand_stages import run_positional_demand, SUBDIR
            target = prepare_stage_dir(output_dir, data_dir, reference_dir, SUBDIR, extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 11B: positional NFL movement demands — descriptive audit")
            return 0 if run_positional_demand(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    if args.stage == "figures-nfl":
        try:
            from src.visualization.nfl_stages import run_nfl_figures
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "figures", extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 09A: publication figures F01 and F02")
            return 0 if run_nfl_figures(data_dir, output_dir, target, effectiveness_reference,
                                        args.skip_reference) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    if args.stage == "figures-combine":
        try:
            from src.visualization.combine_stages import run_combine_figures
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "figures", extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 09B: publication figures F03 and F04")
            return 0 if run_combine_figures(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    if args.stage == "figures-predictive":
        try:
            from src.visualization.predictive_stages import run_predictive_figures
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "figures", extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 09C: publication figure F05")
            return 0 if run_predictive_figures(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    if args.stage in ("figures-traits", "figures-protocol"):
        try:
            from src.visualization.final_figure_stages import run_trait_figure, run_protocol_figure
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "figures", extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            if args.stage == "figures-traits":
                print("Stage 09D: publication figure F06")
                return 0 if run_trait_figure(data_dir, output_dir, target) else 1
            print("Stage 09E: publication figure F07")
            return 0 if run_protocol_figure(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    if args.stage == "figures-robustness":
        try:
            from src.analysis.publication_robustness import run_publication_robustness
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "figures/robustness", extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 09F: scientific robustness and context audit")
            return 0 if run_publication_robustness(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError, ArithmeticError) as exc:
            print(f"FAILED: {exc}")
            return 1

    if args.stage == "submission-v1":
        try:
            from src.submission.assembly import run_submission
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "submission/v1", extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 10: V1 submission assembly")
            return 0 if run_submission(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    if args.stage == "figures-story":
        try:
            from src.visualization.story_stages import run_story_figures
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "figures/storytelling", extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 09G: football-first storytelling figures")
            return 0 if run_story_figures(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    if args.stage == "case-context":
        try:
            from src.case_studies.protection_context import run_protection_context
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "case_studies/protection_context", extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 08D: supplemental protection-context coverage")
            return 0 if run_protection_context(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    # 08C is an explicit approval of already-reconstructed cases. No cohort
    # rebuild or tracking scan is necessary; verify all relevant fingerprints.
    if args.stage == "case-finalize":
        try:
            from src.case_studies.final_selection import run_case_finalization
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "case_studies/selection", extra_refs)
            print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
            print("Stage 08C: final case-study selection")
            return 0 if run_case_finalization(data_dir, output_dir, target) else 1
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAILED: {exc}")
            return 1

    print("NFL BIG DATA BOWL 2027 | OL ANALYTICS")
    print("Stage 01: source inventory")
    print(f"Python:       {sys.version.split()[0]}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data:         {data_dir}")
    print(f"Outputs:      {output_dir}\n")
    if not check_sources(data_dir):
        print("FAILED: check the source directory above before continuing.")
        return 1
    print("PASS: source inventory complete.")
    if args.stage == "inventory":
        print("No tracking data loaded or output files written.")
        return 0

    print("\nStage 02: original OL eligibility audit")
    try:
        # Protect historical reference roots before writing any stage outputs.
        prepare_stage_dir(output_dir, data_dir, reference_dir, "audits", extra_refs)
        ok, primary = run_cohort(data_dir, output_dir, reference_dir, args.skip_reference)
        if not ok or args.stage == "cohort":
            return 0 if ok else 1

        if args.stage in ("combine-prep", "combine-drop", "combine-wave", "combine-mirror", "combine-integrated"):
            from src.features.combine.stages import run_combine_preparation
            folder = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "features/combine/prepared", extra_refs)
            print("\nStage 05A: shared Combine movement preparation")
            ok, prepared = run_combine_preparation(
                data_dir, primary, folder, prep_reference, drop_reference,
                skip_reference=args.skip_reference, trusted_pickles=args.compare_prepared_pickles,
            )
            if not ok or args.stage == "combine-prep":
                return 0 if ok else 1
            from src.features.combine.drop_stages import run_pass_rush_drop
            from src.features.combine.wave_stages import run_five_yard_wave
            from src.features.combine.mirror_stages import run_passpro_mirror
            stages = (
                ("drop", "combine-drop", "pass_rush_drop", "05B", "Pass Rush Drop", run_pass_rush_drop, drop_reference),
                ("wave", "combine-wave", "5yard_wave", "05C", "Five-Yard Wave", run_five_yard_wave, wave_reference),
                ("mirror", "combine-mirror", "passpro_mirror", "05D", "PassPro Mirror", run_passpro_mirror, mirror_reference),
            )
            drill_folders = {}
            for key, stage, subdir, number, label, run_stage, historical in stages:
                if args.stage not in (stage, "combine-integrated"):
                    continue
                target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                           f"features/combine/{subdir}", extra_refs)
                print(f"\nStage {number}: {label} movement features")
                ok = run_stage(prepared["combine_movement.csv"], target, historical,
                               folder / "combine_preparation_manifest.json", skip_reference=args.skip_reference)
                if not ok or args.stage == stage:
                    return 0 if ok else 1
                drill_folders[key] = target
            from src.features.combine.integration_stages import run_combine_integration
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "features/combine/integrated", extra_refs)
            print("\nStage 05E: integrated Combine movement profiles")
            return 0 if run_combine_integration(
                folder, drill_folders, target, integration_reference, skip_reference=args.skip_reference,
            ) else 1

        from src.features.nfl.stages import run_opportunities, run_movement, reuse_verified_movement
        folder = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                   "features/nfl", extra_refs)
        print("\nStage 03A: NFL pass-protection opportunities")
        ok, opportunities = run_opportunities(data_dir, primary, folder, movement_reference,
                                               args.skip_reference)
        if not ok or args.stage == "opportunities":
            return 0 if ok else 1

        if args.stage == "translation":
            print("\nStage 06A.2: verified Combine-to-NFL movement translation inputs")
            features = reuse_verified_movement(data_dir, folder, movement_reference, args.skip_reference)
            from src.analysis.translation_stages import run_translation
            target = prepare_stage_dir(output_dir, data_dir, reference_dir, "analysis/translation", extra_refs)
            return 0 if run_translation(data_dir, output_dir, primary, folder, features, target,
                                        translation_reference, args.skip_reference) else 1

        if args.stage in ("direct-targets", "combine-effectiveness"):
            features = reuse_verified_movement(data_dir, folder, movement_reference, args.skip_reference)
            from src.analysis.direct_effectiveness_stages import run_direct_targets, run_direct_effectiveness
            targets_folder = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                               "analysis/effectiveness/direct_targets", extra_refs)
            if args.stage == "direct-targets":
                print("\nStage 06B.1: direct-association NFL player targets")
                return 0 if run_direct_targets(features, folder, targets_folder, effectiveness_reference,
                                              args.skip_reference) else 1
            print("\nStage 06B.2: direct Combine-to-NFL effectiveness associations")
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "analysis/combine_effectiveness", extra_refs)
            return 0 if run_direct_effectiveness(data_dir, output_dir, primary, folder, features,
                targets_folder, target, direct_reference, args.skip_reference) else 1

        if args.stage == "case-inspection":
            features = reuse_verified_movement(data_dir, folder, movement_reference, args.skip_reference)
            from src.case_studies.inspection_stage import run_case_inspection
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "case_studies/inspection", extra_refs)
            print("\nStage 08B: approved case-study trajectory inspection")
            return 0 if run_case_inspection(data_dir, output_dir, primary, opportunities,
                                            folder, features, target) else 1

        if args.stage == "case-candidates":
            features = reuse_verified_movement(data_dir, folder, movement_reference, args.skip_reference)
            from src.case_studies.stages import run_case_candidates
            target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                       "case_studies/candidates", extra_refs)
            print("\nStage 08A: case-study candidate selection")
            return 0 if run_case_candidates(data_dir, output_dir, primary, folder, features, target) else 1

        if args.stage in ("predictive-evaluation", "predictive-robustness"):
            features = reuse_verified_movement(data_dir, folder, movement_reference, args.skip_reference)
            from src.modeling.predictive_validation_stages import (
                load_primary_evidence, run_paired_evaluation, run_predictive_robustness)
            players, predictions, performance, lineage = load_primary_evidence(
                data_dir, output_dir, primary, folder, features)
            evaluation_folder = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                                   "modeling/evaluation", extra_refs)
            if args.stage == "predictive-evaluation":
                print("\nStage 07C: paired held-out predictive evaluation")
                return 0 if run_paired_evaluation(predictions, lineage, evaluation_folder,
                                                  predictive_reference, args.skip_reference) else 1
            target = prepare_stage_dir(output_dir, data_dir, reference_dir, "modeling/robustness", extra_refs)
            print("\nStage 07D: repeated validation and sensitivity")
            return 0 if run_predictive_robustness(players, features, predictions, performance, lineage,
                evaluation_folder, target, predictive_reference, args.skip_reference) else 1

        if args.stage in ("predictive-prep", "predictive-models"):
            features = reuse_verified_movement(data_dir, folder, movement_reference, args.skip_reference)
            from src.modeling.predictive_stages import run_predictive_preparation, run_primary_prediction
            prep_folder = prepare_stage_dir(output_dir, data_dir, reference_dir,"modeling/prepared",extra_refs)
            print("\nStage 07A: predictive preparation and NFL target construction")
            ok,players,population=run_predictive_preparation(data_dir,output_dir,primary,folder,features,
                prep_folder,predictive_reference,args.skip_reference)
            if not ok or args.stage == "predictive-prep":
                return 0 if ok else 1
            target=prepare_stage_dir(output_dir,data_dir,reference_dir,"modeling/primary",extra_refs)
            print("\nStage 07B: nested draft-class holdout modeling")
            return 0 if run_primary_prediction(players,population,prep_folder,target,predictive_reference,args.skip_reference) else 1

        print("\nStage 03B: NFL base movement features")
        if args.reuse_movement:
            features = reuse_verified_movement(data_dir, folder, movement_reference, args.skip_reference)
        else:
            profile_folder = (prepare_stage_dir(output_dir, data_dir, reference_dir,
                                               "features/nfl/profiles", extra_refs)
                              if args.stage == "nfl-profiles" else None)
            ok = run_movement(data_dir, opportunities, folder, movement_reference, args.skip_reference,
                              profile_folder=profile_folder)
            if not ok or args.stage in ("movement", "nfl-profiles"):
                return 0 if ok else 1
            import pandas as pd
            features = pd.read_csv(folder / "nfl_movement_opportunity_features.csv", low_memory=False)

        from src.analysis.effectiveness import run_effectiveness
        target = prepare_stage_dir(output_dir, data_dir, reference_dir,
                                   "analysis/effectiveness", extra_refs)
        print("\nStage 04A: joint NFL movement effectiveness")
        return 0 if run_effectiveness(features, target, effectiveness_reference,
                                      args.skip_reference, joint_only=args.stage == "joint") else 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"FAILED: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
