"""Stage 09A: verify approved case/cohort outputs and render F01–F02."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (CASE_PUBLICATION_CONFIG, JOINT_EFFECTIVENESS_ANCHORS,
                    PUBLICATION_STYLE, WINDOW_ANCHORS, PROFILE_LEVELS)
from src.analysis.translation_stages import load_passed_manifest
from src.analysis.direct_effectiveness_stages import versions
from src.analysis.nfl_joint import prepare_primary, prepare_joint, observed_profiles, profile_contrasts
from src.analysis.effectiveness import REFERENCE_KEYS
from src.case_studies.final_selection import verify_inspection, INSPECTION_MANIFEST
from src.data_validation import compare_keyed_tables, compare_effectiveness_reference
from src.features.combine.stages import sha256_file
from src.features.combine.integration_stages import read_verified_table
from src.visualization.nfl_figures import F01, F02, select_f01, build_f02_data, plot_f01, plot_f02
from src.visualization.style import export_figure

MANIFEST = "figure_manifest_09a.json"


def _verified_case_inputs(data_dir, output_dir):
    selection = output_dir / "case_studies/selection"
    inspection = output_dir / "case_studies/inspection"
    path = selection / "case_selection_manifest.json"
    digest = sha256_file(path)
    selected = load_passed_manifest(path)
    if selected.get("stage") != "08C" or selected.get("final_selection") is not True or (
        selected.get("selection_config") != CASE_PUBLICATION_CONFIG
    ):
        raise ValueError("08C selection is missing, changed, or not approved.")
    # Check current raw source signatures, parent hashes, inspection CSVs and review plots.
    inspected, inspection_hash = verify_inspection(data_dir, output_dir, inspection)
    if selected.get("inspection_manifest_sha256") != inspection_hash or (
        selected.get("source_lineage") != inspected.get("source_lineage")
    ):
        raise ValueError("08C refers to stale inspection outputs; run and approve case-finalize again.")
    table = read_verified_table(selection, selected, "case_publication_selection.csv")
    config_path = selection / "case_publication_config.json"
    if sha256_file(config_path) != selected["output_sha256"][config_path.name] or (
        json.loads(config_path.read_text(encoding="utf-8")) != CASE_PUBLICATION_CONFIG
    ):
        raise ValueError("08C selection configuration changed.")
    row = table.loc[table["figure"].eq("F01") & table["disposition"].eq("primary")]
    if len(row) != 1:
        raise ValueError("Expected exactly one approved primary F01 case.")
    row = row.iloc[0]
    inputs = selected["figure_case_inputs"]["F01"]
    expected = {"case_inspection_play_pairs.csv","case_nfl_context.csv","case_nfl_first_second_frames.csv"}
    if set(inputs) != expected or any(inspected["output_sha256"].get(k) != v for k,v in inputs.items()):
        raise ValueError("F01 figure input fingerprints differ from 08B.")
    t = {k: read_verified_table(inspection, inspected, k) for k in inputs}
    pairs = t["case_inspection_play_pairs.csv"]
    pair = pairs.loc[pairs["candidate_id"].eq(row["case_id"])]
    if len(pair) != 1:
        raise ValueError("Approved F01 play pair missing.")
    pair = pair.iloc[0]
    identity = json.loads(row["identity_json"])
    if any(int(pair[k]) != v for k,v in identity.items()):
        raise ValueError("Approved F01 play identity differs.")
    rows, paths = select_f01(t["case_nfl_context.csv"], t["case_nfl_first_second_frames.csv"], pair)
    if sha256_file(path) != digest:
        raise ValueError("Case selection changed during F01 read.")
    lineage = {
        "case_studies/selection/case_selection_manifest.json": digest,
        f"case_studies/inspection/{INSPECTION_MANIFEST}": inspection_hash,
        **{f"case_studies/inspection/{k}":v for k,v in inputs.items()},
        "case_studies/selection/case_publication_selection.csv": selected["output_sha256"]["case_publication_selection.csv"],
    }
    return selected, rows, paths, lineage


def _require_checks(checks, label, allow_not_checked=False):
    allowed = {"PASS","NOT_CHECKED"} if allow_not_checked else {"PASS"}
    if checks.empty or not checks["status"].isin(allowed).all():
        raise ValueError(f"{label} failed; inspect source outputs before rendering.")


def load_f02_inputs(output_dir, reference, selected, skip_reference):
    """Use production point estimates, verify supporting data and legacy parity."""
    folder = output_dir / "analysis/effectiveness"
    names = ["joint_movement_observed_profiles.csv", "joint_movement_standardized_profiles.csv",
             "joint_movement_profile_contrasts.csv", "effectiveness_anchor_parity.csv",
             "effectiveness_reference_parity.csv", "effectiveness_run_info.json"]
    lineage = {f"analysis/effectiveness/{n}": sha256_file(folder / n) for n in names}
    obs, std, contrasts, anchors, historical_parity = [pd.read_csv(folder / n) for n in names[:5]]
    if lineage["analysis/effectiveness/joint_movement_observed_profiles.csv"] != selected["source_lineage"]["e01_observed_profiles_sha256"]:
        raise ValueError("Observed effectiveness source changed after case approval.")
    _require_checks(anchors.loc[anchors["evidence"].eq("E01")], "E01 saved anchors")
    _require_checks(historical_parity, "Saved effectiveness comparison", allow_not_checked=True)
    run_info = json.loads((folder / names[-1]).read_text(encoding="utf-8"))
    if run_info.get("joint_population") != WINDOW_ANCHORS["primary_1s_opportunities"]:
        raise ValueError("Effectiveness run info does not describe the primary cohort.")
    # Read the verified production feature cache (not season tracking) to validate
    # population support and observed cells with the existing analysis definitions.
    base_relative = "features/nfl/nfl_movement_opportunity_features.csv"
    base_path = output_dir / base_relative
    base_hash = selected["source_lineage"]["nfl_base_feature_sha256"]
    if sha256_file(base_path) != base_hash:
        raise ValueError("NFL movement base changed since the case selection.")
    features = pd.read_csv(base_path, low_memory=False)
    primary = prepare_primary(features)
    population = {"opportunities":len(primary), "pressures":int(primary.pressure_flag.sum()),
                  "players":int(primary.nfl_id.nunique()), "games":int(primary.game_id.nunique()),
                  "first_season":int(primary.season.min()), "last_season":int(primary.season.max())}
    for k in ("opportunities","pressures","players","games"):
        if population[k] != WINDOW_ANCHORS[f"primary_1s_{k}"]:
            raise ValueError(f"F02 cohort support differs: {k}.")
    observed_recheck = observed_profiles(prepare_joint(primary))
    c1, _ = compare_keyed_tables(observed_recheck, obs, names[0], REFERENCE_KEYS[names[0]])
    c2, _ = compare_keyed_tables(profile_contrasts(std), contrasts, names[2], REFERENCE_KEYS[names[2]])
    _require_checks(c1,"Observed profile replay")
    _require_checks(c2,"Standardized contrast cross-check")
    table = build_f02_data(std,obs)
    ix = table.set_index(["depth_group","lateral_group"])["standardized_pressure_pct"]
    reproduced = {
        "low_depth_high_lateral_pct":float(ix.loc["Low","High"]),
        "high_depth_low_lateral_pct":float(ix.loc["High","Low"]),
        "joint_profile_spread_pp":float(ix.loc["High","Low"]-ix.loc["Low","High"]),
    }
    c3 = pd.DataFrame([{"dataset":names[1], "check":k,
                        "status":"PASS" if round(v,3)==JOINT_EFFECTIVENESS_ANCHORS[k] else "MISMATCH",
                        "mismatches":int(round(v,3)!=JOINT_EFFECTIVENESS_ANCHORS[k]),
                        "detail":"Existing Step 04 E01 rounded anchor"} for k,v in reproduced.items()])
    _require_checks(c3,"E01 standardized anchors")
    # Step 04 predates per-file manifests. For the existing local outputs, repeat
    # the original standardized CSV parity checks rather than trusting a number
    # copied into a plotting script. Clean Kaggle runs can omit historical data.
    ref_checks = []
    for n,t in zip(names[:3],[obs,std,contrasts]):
        check, _ = compare_effectiveness_reference(t, reference / n, REFERENCE_KEYS[n], skip=skip_reference)
        _require_checks(check, f"Current historical comparison: {n}", allow_not_checked=True)
        ref_checks.append(check)
    lineage[base_relative] = base_hash
    # Capture exact data hashes at render. A legacy table was not independently
    # fingerprinted at Step 04, even if historical comparison passes now.
    historical_check = pd.concat(ref_checks, ignore_index=True)
    validation = pd.concat([c1.assign(validation="observed_replay"), c2.assign(validation="contrast_replay"),
                            c3.assign(validation="E01_anchor"), historical_check.assign(validation="historical_reference")],
                           ignore_index=True)
    if sha256_file(base_path) != base_hash or any(sha256_file(output_dir / k)!=v for k,v in lineage.items()):
        raise ValueError("F02 sources changed during data validation.")
    sensitivity = contrasts.loc[contrasts["model"].eq("Position interaction") & contrasts["position"].isin(["G","T"])].copy()
    if set(sensitivity.position) != {"G","T"}:
        raise ValueError("Expected G and T position-specific sensitivity results.")
    return table, population, sensitivity, validation, lineage, historical_check.status.eq("PASS").all()


def _write_csv(folder, name, table):
    path = folder / name
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Refusing to write via symlink: {path}")
    table.to_csv(path,index=False)
    return sha256_file(path)


def run_nfl_figures(data_dir, output_dir, folder, reference, skip_reference=False):
    """No raw tracking scan or re-estimation. Produce two figures and their source maps."""
    for prior in (output_dir / "case_studies", output_dir / "analysis", output_dir / "features"):
        if folder.resolve().is_relative_to(prior.resolve()) or prior.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Figures must not overlap prior pipeline outputs.")
    path = folder / MANIFEST
    if path.is_symlink():
        raise ValueError("Refusing to write through symlink.")
    path.write_text(json.dumps({"passed":False,"stage":"09A"}),encoding="utf-8")
    selected, rows, paths, f01_lineage = _verified_case_inputs(data_dir, output_dir)
    print("[PASS] F01 approved case identity, observed coordinates, context and P90 verified.")
    cells, population, sensitivity, validation, f02_lineage, historical = load_f02_inputs(
        output_dir, reference, selected, skip_reference
    )
    print("[PASS] F02 nine-cell support, cohort replay, contrast and E01 anchors.")
    print(f"F02 historical CSV parity: {'PASS' if historical else 'NOT FULLY CHECKED'}")
    fx = {**export_figure(plot_f01(rows,paths),folder,F01),
          **export_figure(plot_f02(cells,population),folder,F02)}
    tables = {
        "F01_plot_coordinates.csv":paths, "F01_play_context.csv":rows,
        "F02_plot_data.csv":cells, "F02_position_sensitivity.csv":sensitivity,
        "F02_figure_validation.csv":validation,
    }
    hashes = {name:_write_csv(folder,name,table) for name,table in tables.items()}
    g = sensitivity.set_index("position")["joint_profile_spread_pp"]
    d = cells.set_index(["depth_group","lateral_group"])["standardized_pressure_pct"]
    n = population["opportunities"]
    a = rows.iloc[0]
    captions = pd.DataFrame([
        {"figure_id":"F01","evidence_id":"E01","title":"Same blocker, two different first seconds",
         "png":F01+".png","pdf":F01+".pdf","module":"src.visualization.nfl_figures:plot_f01",
         "source_data":"F01_plot_coordinates.csv; F01_play_context.csv",
         "caption_notes":f"Selected same-game pair for {a.display_name} (game {int(a.game_id)}), with identical recorded alignment, formation and one recorded rusher. Eleven observed snap-relative positions per play, using audited direction normalization. No defender or assignment inferred. Pressure labels are blocker-specific. Different play contexts; descriptive illustration, not a causal test.",
         "units":"yards; yards/second; seconds","uncertainty":"Two selected opportunities, not a population estimate."},
        {"figure_id":"F02","evidence_id":"E01","title":"Pressure varies with depth and lateral mobility",
         "png":F02+".png","pdf":F02+".pdf","module":"src.visualization.nfl_figures:plot_f02",
         "source_data":"F02_plot_data.csv; F02_position_sensitivity.csv",
         "caption_notes":f"Joint interaction GLM context-standardized rates over the {n:,} eligible opportunities. Profiles use actual C/G/T position-relative outer quintiles and middle three quintiles, not MPB tertiles. Low depth/high lateral {d.loc['Low','High']:.2f}% vs high depth/low lateral {d.loc['High','Low']:.2f}% (difference {d.loc['High','Low']-d.loc['Low','High']:.2f} pp, calculated before rounding). Observed counts are cell support, not denominators for standardized rates. Separate G and T interaction spreads {g.loc['G']:.2f} and {g.loc['T']:.2f} pp; C interaction not estimated due to insufficient joint support. Observational, not causal.",
         "units":"percent; percentage points; opportunities","uncertainty":"Original cell-level CIs not exported. Point estimates shown with observed cell support; no new intervals inferred."},
    ])
    hashes["figure_inventory_09a.csv"] = _write_csv(folder,"figure_inventory_09a.csv",captions)
    manifest = {"passed":True,"stage":"09A","versions":versions(),"style":PUBLICATION_STYLE,
                "population":population,"figures":{
                    "F01":{"evidence_id":"E01","source_sha256":f01_lineage,
                           "outputs":[F01+".png",F01+".pdf","F01_plot_coordinates.csv","F01_play_context.csv"]},
                    "F02":{"evidence_id":"E01","source_sha256":f02_lineage,
                           "outputs":[F02+".png",F02+".pdf","F02_plot_data.csv","F02_position_sensitivity.csv","F02_figure_validation.csv"]}},
                "historical_effectiveness_parity_complete":bool(historical),
                "limitation":"Legacy Step 04 had no standardized-table hash before 09A. Current table checked against saved contrasts/support and E01 anchors, and compared with original reference when available. No statistical model refitted. Inspection data and case choices verified; full figure review remains required.",
                "output_sha256":{**fx,**hashes}}
    # Do not publish a passed manifest if any source changed while rendering.
    for source in (f01_lineage,f02_lineage):
        if any(sha256_file(output_dir / k)!=v for k,v in source.items()):
            raise ValueError("Figure source changed during rendering.")
    path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(f"\n[PASS] F01 and F02 PNG + PDF, plot data, caption notes and fingerprints.\nExports: {folder}")
    print("PASS: Step 09A. Review publication figures before F03.")
    return True
