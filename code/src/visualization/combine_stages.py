"""Stage 09B: publication measurement and translation figures from verified artifacts."""
import json

import pandas as pd

from config import CASE_PUBLICATION_CONFIG, PUBLICATION_STYLE, TRANSLATION_ROUNDED_ANCHORS
from src.analysis.translation_stages import load_passed_manifest
from src.analysis.direct_effectiveness_stages import versions
from src.case_studies.final_selection import verify_inspection, FIGURE_INPUTS, INSPECTION_MANIFEST
from src.features.combine.integration_stages import read_verified_table
from src.features.combine.stages import sha256_file
from src.visualization.nfl_stages import _write_csv, _require_checks, MANIFEST as NFL_MANIFEST
from src.visualization.combine_figures import (
    F03, F04, build_f03_data, build_f04_data, build_translation_case, plot_f03, plot_f04,
)
from src.visualization.style import export_figure

MANIFEST = "figure_manifest_09b.json"


def verify_prior_figures(output_dir, folder):
    path = folder / NFL_MANIFEST
    m = load_passed_manifest(path)
    if m.get("stage") != "09A" or m.get("style") != PUBLICATION_STYLE or set(m["figures"]) != {"F01", "F02"}:
        raise ValueError("F01/F02 must be completed with the current shared publication style.")
    for name,digest in m["output_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"09A output changed: {name}")
    for v in m["figures"].values():
        for name,digest in v["source_sha256"].items():
            if sha256_file(output_dir/name) != digest:
                raise ValueError(f"09A source changed: {name}")
    return sha256_file(path)


def load_case_inputs(data_dir, output_dir):
    selection = output_dir/"case_studies/selection"
    inspection = output_dir/"case_studies/inspection"
    path = selection/"case_selection_manifest.json"
    digest = sha256_file(path)
    selected = load_passed_manifest(path)
    if selected.get("stage") != "08C" or selected.get("final_selection") is not True or selected.get("selection_config") != CASE_PUBLICATION_CONFIG:
        raise ValueError("Run and approve 08C before publication.")
    inspected, ih = verify_inspection(data_dir, output_dir, inspection)
    if selected["inspection_manifest_sha256"] != ih or selected["source_lineage"] != inspected["source_lineage"]:
        raise ValueError("Stale publication selection.")
    cfg_path = selection/"case_publication_config.json"
    if sha256_file(cfg_path) != selected["output_sha256"][cfg_path.name] or json.loads(cfg_path.read_text(encoding="utf-8")) != CASE_PUBLICATION_CONFIG:
        raise ValueError("Selection config changed.")
    rows = read_verified_table(selection,selected,"case_publication_selection.csv")
    src = {"case_studies/selection/case_selection_manifest.json":digest,
           "case_studies/selection/case_publication_selection.csv":selected["output_sha256"]["case_publication_selection.csv"],
           "case_studies/selection/case_publication_config.json":selected["output_sha256"][cfg_path.name],
           f"case_studies/inspection/{INSPECTION_MANIFEST}":ih}
    tables, choices = {}, {}
    for figure in ("F03","F04"):
        row = rows.loc[rows.figure.eq(figure)&rows.disposition.eq("primary")]
        if len(row)!=1:
            raise ValueError(f"{figure}: expected one approved case.")
        choices[figure]=row.iloc[0]
        inputs=selected["figure_case_inputs"][figure]
        if set(inputs)!=set(FIGURE_INPUTS[figure]) or any(inspected["output_sha256"].get(k)!=v for k,v in inputs.items()):
            raise ValueError(f"{figure}: selected input fingerprints differ from inspection.")
        tables[figure]={k:read_verified_table(inspection,inspected,k) for k in inputs}
        src.update({f"case_studies/inspection/{k}":v for k,v in inputs.items()})
    return selected,choices,tables,src


def parent_tables(output_dir,relative,expected,names):
    path=output_dir/relative
    if sha256_file(path)!=expected:
        raise ValueError(f"Publication parent fingerprint differs: {relative}")
    m=load_passed_manifest(path)
    tables={n:read_verified_table(path.parent,m,n) for n in names}
    src={relative:expected,**{str((path.parent/n).relative_to(output_dir).as_posix()):m["output_sha256"][n] for n in names}}
    return tables,src


def run_combine_figures(data_dir, output_dir, folder):
    """No model fits or season scans; reconstruct the plot windows from 08B."""
    for prior in (output_dir/"case_studies",output_dir/"analysis",output_dir/"features"):
        if folder.resolve().is_relative_to(prior.resolve()) or prior.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Figures must not overlap prior pipeline outputs.")
    path=folder/MANIFEST
    if path.is_symlink():
        raise ValueError("Refusing to write through symlink.")
    path.write_text(json.dumps({"passed":False,"stage":"09B"}),encoding="utf-8")
    previous=verify_prior_figures(output_dir,folder)
    print("[PASS] F01/F02 source fingerprints, outputs and publication style.")
    selected,choices,tables,src=load_case_inputs(data_dir,output_dir)
    lineage=selected["source_lineage"]
    i,extra=parent_tables(output_dir,"features/combine/integrated/combine_integration_manifest.json",
                           lineage["combine_integration_manifest_sha256"],
                           ["combine_movement_coverage_summary.csv","combine_cross_drill_summary.csv","combine_integration_parity_counts.csv"])
    src.update(extra)
    _require_checks(i["combine_integration_parity_counts.csv"],"Integrated Combine anchors")
    coverage=i["combine_movement_coverage_summary.csv"]
    if coverage.set_index("source_drill").features.to_dict()!={"Five-Yard Wave":12,"Pass Rush Drop":10,"PassPro Mirror":10}:
        raise ValueError("Unexpected integrated feature inventory.")
    ident=json.loads(choices["F03"].identity_json)
    if ident!={"nfl_id":CASE_PUBLICATION_CONFIG["drill_example_player_id"],"recording_ids":CASE_PUBLICATION_CONFIG["drill_example_recordings"]}:
        raise ValueError("F03 approved player/recording selection differs.")
    f3=tables["F03"]
    inv=f3["case_combine_recording_inventory.csv"]
    inv=inv.loc[inv.nfl_id.eq(ident["nfl_id"])]
    if inv.groupby("drill").recording_id.apply(lambda s:sorted(s.tolist())).to_dict()!=ident["recording_ids"]:
        raise ValueError("F03 recording inventory differs.")
    points,metrics,events=build_f03_data(f3,ident)
    print("[PASS] F03 approved player, all four recordings, measurement windows and metric replay.")
    t,extra=parent_tables(output_dir,"analysis/translation/translation_manifest.json",lineage["translation_manifest_sha256"],
                           ["combine_nfl_adjusted_relationships.csv","combine_nfl_analysis_mapping.csv","translation_parity_counts.csv"])
    src.update(extra)
    _require_checks(t["translation_parity_counts.csv"],"Translation anchors")
    primary=build_f04_data(t["combine_nfl_adjusted_relationships.csv"],t["combine_nfl_analysis_mapping.csv"])
    if round(float(primary.iloc[0].fully_adjusted_rho),3)!=TRANSLATION_ROUNDED_ANCHORS["early_depth_adjusted"]:
        raise ValueError("F04 early-depth anchor differs.")
    f4=tables["F04"]
    pairs=f4["case_inspection_translation_pairs.csv"]
    pair=pairs.loc[pairs.candidate_id.eq(choices["F04"].case_id)]
    if len(pair)!=1:
        raise ValueError("F04 approved pair missing.")
    pair=pair.iloc[0]
    if any(int(pair[k])!=v for k,v in json.loads(choices["F04"].identity_json).items()):
        raise ValueError("F04 approved pair identity differs.")
    case,attempts,dist=build_translation_case(pair,f4["case_translation_nfl_distributions.csv"],
        f4["case_translation_nfl_summary.csv"],f4["case_drop_recording_features.csv"],f4["case_inspection_actual_alignment.csv"])
    print("[PASS] F04 five primary mappings, interval anchors, observed Drop attempts and NFL distributions.")
    print(primary[["relationship_id","players","fully_adjusted_rho","ci_lower","ci_upper"]].round(3).to_string(index=False))
    hashes={**export_figure(plot_f03(points,metrics,events,coverage),folder,F03),
            **export_figure(plot_f04(primary,case,attempts),folder,F04)}
    output_tables={"F03_plot_coordinates.csv":points,"F03_metric_summary.csv":metrics,
                   "F03_wave_events.csv":events,"F03_cohort_feature_coverage.csv":coverage,
                   "F03_cross_drill_summary.csv":i["combine_cross_drill_summary.csv"],
                   "F04_primary_intervals.csv":primary,"F04_case_summary.csv":case,
                   "F04_case_drop_attempts.csv":attempts,"F04_case_nfl_distributions.csv":dist}
    for name,table in output_tables.items():
        hashes[name]=_write_csv(folder,name,table)
    captions=pd.DataFrame([
        {"figure_id":"F03","evidence_id":"E03","title":"Three drills capture different movement characteristics",
         "png":F03+".png","pdf":F03+".pdf","module":"src.visualization.combine_figures:plot_f03",
         "source_data":"F03_plot_coordinates.csv; F03_metric_summary.csv; F03_wave_events.csv; F03_cohort_feature_coverage.csv; F03_cross_drill_summary.csv",
         "caption_notes":"Selected Tyler Guyton recordings; both Drop attempts, single Wave and Mirror. Drop paths aligned to estimated movement onset; Wave and Mirror paths aligned to first plotted phase frame; time aligned to estimated onset. Wave lateral velocity is smoothed, and dashed markers are estimated reversal transition times. Mirror P90 uses absolute coordinate-derived lateral velocities of valid intervals excluding the first phase interval. Spatial axes retain equal scale within each panel, not across drills. 32 integrated features are descriptive measurements, not evidence of 32 independent abilities.",
         "units":"yards; yards/second; yards/second squared; seconds","uncertainty":"Selected recordings; estimated onset and segmentation; sparse repetitions; no coach cues, contact forces or footwork inferred."},
        {"figure_id":"F04","evidence_id":"E04","title":"Direct movement translation remains uncertain",
         "png":F04+".png","pdf":F04+".pdf","module":"src.visualization.combine_figures:plot_f04",
         "source_data":"F04_primary_intervals.csv; F04_case_summary.csv; F04_case_drop_attempts.csv; F04_case_nfl_distributions.csv",
         "caption_notes":f"All five primary adjusted rank correlations from Step 06A. Controls: draft class and pre-draft IOL/T. Pointwise player bootstrap intervals stratified by class and position; {int(primary.ci_excludes_zero.sum())}/{len(primary)} exclude zero. Selected 2024 tackles compare valid observed Drop repetitions (two vs one) and all eligible NFL first-second depth observations (775 vs 1,081); actual tackle alignment shares {case.iloc[0].actual_t_share_pct:.2f}% and {case.iloc[1].actual_t_share_pct:.2f}%. Diamonds are medians; NFL segments are interquartile ranges, not confidence intervals. Different task windows and selected case; not independent validation.",
         "units":"correlation; yards; opportunities","uncertainty":"Pointwise, not simultaneous intervals; selected drill/NFL contrast descriptive only."}])
    hashes["figure_inventory_09b.csv"]=_write_csv(folder,"figure_inventory_09b.csv",captions)
    if any(sha256_file(output_dir/k)!=v for k,v in src.items()) or sha256_file(folder/NFL_MANIFEST)!=previous:
        raise ValueError("Figure sources changed during rendering.")
    path.write_text(json.dumps({"passed":True,"stage":"09B","versions":versions(),"style":PUBLICATION_STYLE,
        "previous_figure_manifest_sha256":previous,"source_sha256":src,"figures":{
         "F03":{"evidence_id":"E03","outputs":[F03+".png",F03+".pdf",*[k for k in output_tables if k.startswith("F03")]]},
         "F04":{"evidence_id":"E04","outputs":[F04+".png",F04+".pdf",*[k for k in output_tables if k.startswith("F04")]]}},
        "output_sha256":hashes,"limitation":"Selected demonstrations are descriptive; no refits, new associations or new case selection."},indent=2)+"\n",encoding="utf-8")
    print(f"\n[PASS] F03/F04 PNG + PDF, plot data, caption notes and fingerprints.\nExports: {folder}\nPASS: Step 09B. Review F03 and F04 before F05.")
    return True
