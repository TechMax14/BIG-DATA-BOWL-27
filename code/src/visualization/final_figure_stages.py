"""Steps 09D/E: descriptive profiles and a strictly untested protocol."""
import json
import pandas as pd

from config import PUBLICATION_STYLE, CASE_PUBLICATION_CONFIG
from src.analysis.translation_stages import load_passed_manifest
from src.analysis.direct_effectiveness_stages import versions
from src.case_studies.final_selection import verify_inspection, FIGURE_INPUTS, INSPECTION_MANIFEST, PARENTS
from src.features.combine.stages import sha256_file
from src.features.combine.integration_stages import read_verified_table
from src.modeling.predictive_validation_stages import read_exact_artifact
from src.visualization.combine_stages import verify_prior_figures
from src.visualization.nfl_stages import _write_csv
from src.visualization.style import export_figure
from src.visualization.trait_figures import F06, CANDIDATE_ID, IDS, build_f06_data, plot_f06
from src.visualization.protocol_figures import F07, PROTOCOL_VERSION, proposal_tables, plot_f07

MANIFEST_D="figure_manifest_09d.json"
MANIFEST_E="figure_manifest_09e.json"


def verify_chain(data_dir, output_dir, folder, through="09C"):
    previous=verify_prior_figures(output_dir,folder)
    for stage,figures in [("09B",{"F03","F04"}),("09C",{"F05"}),("09D",{"F06"})]:
        path=folder/f"figure_manifest_{stage.lower()}.json"
        digest=sha256_file(path)
        m=load_passed_manifest(path)
        if (m.get("stage")!=stage or m.get("style")!=PUBLICATION_STYLE or set(m["figures"])!=figures
            or m.get("previous_figure_manifest_sha256")!=previous):
            raise ValueError(f"{stage} publication lineage differs.")
        for name,h in m["output_sha256"].items():
            if sha256_file(folder/name)!=h:
                raise ValueError(f"{stage} output changed: {name}")
        for name,h in m["source_sha256"].items():
            if sha256_file(output_dir/name)!=h:
                raise ValueError(f"{stage} source changed: {name}")
        if stage=="09C" and sha256_file(data_dir/"combine_results.csv")!=m["combine_results_sha256"]:
            raise ValueError("09C raw Combine results changed.")
        if sha256_file(path)!=digest:
            raise ValueError(f"{stage} manifest changed during verification.")
        previous=digest
        if stage==through:
            return previous
    raise ValueError("Unsupported publication-chain endpoint.")


def begin(output_dir,folder,stage):
    for prior in ("case_studies","analysis","features","modeling"):
        p=output_dir/prior
        if folder.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Publication figures must not overlap upstream outputs.")
    path=folder/f"figure_manifest_{stage.lower()}.json"
    if path.is_symlink():
        raise ValueError("Unsafe figure manifest path.")
    path.write_text(json.dumps({"passed":False,"stage":stage}),encoding="utf-8")
    return path


def finish(path,stage,previous,source,hashes,figure,evidence,outputs,limitation,**extra):
    path.write_text(json.dumps({"passed":True,"stage":stage,"style":PUBLICATION_STYLE,"versions":versions(),
        "previous_figure_manifest_sha256":previous,"source_sha256":source,
        "figures":{figure:{"evidence_id":evidence,"outputs":outputs}},"output_sha256":hashes,
        "limitation":limitation,**extra},indent=2)+"\n",encoding="utf-8")


def run_trait_figure(data_dir,output_dir,folder):
    path=begin(output_dir,folder,"09D")
    previous=verify_chain(data_dir,output_dir,folder)
    print("[PASS] F01–F05 source fingerprints, outputs and publication style.")
    selection=output_dir/"case_studies/selection"
    inspection=output_dir/"case_studies/inspection"
    selected=load_passed_manifest(selection/"case_selection_manifest.json")
    selected_hash=sha256_file(selection/"case_selection_manifest.json")
    inspected,ih=verify_inspection(data_dir,output_dir,inspection)
    if (selected.get("stage")!="08C" or not selected.get("final_selection") or selected.get("selection_config")!=CASE_PUBLICATION_CONFIG
        or selected["inspection_manifest_sha256"]!=ih or selected["source_lineage"]!=inspected["source_lineage"]):
        raise ValueError("F06 publication approval no longer matches inspection.")
    approval=read_verified_table(selection,selected,"case_publication_selection.csv")
    row=approval.loc[approval.figure.eq("F06")&approval.disposition.eq("primary")]
    if len(row)!=1 or row.iloc[0].case_id!=CANDIDATE_ID or json.loads(row.iloc[0].identity_json)!={"a_nfl_id":IDS[0],"b_nfl_id":IDS[1]}:
        raise ValueError("F06 approved case identity changed.")
    inputs=selected["figure_case_inputs"]["F06"]
    if set(inputs)!=set(FIGURE_INPUTS["F06"]) or any(inspected["output_sha256"].get(k)!=v for k,v in inputs.items()):
        raise ValueError("F06 approved inspection fingerprints differ.")
    src={"case_studies/selection/case_selection_manifest.json":selected_hash,
         "case_studies/selection/case_publication_selection.csv":selected["output_sha256"]["case_publication_selection.csv"],
         f"case_studies/inspection/{INSPECTION_MANIFEST}":ih}
    tables={n:read_exact_artifact(inspection,inspected,n) for n in inputs}
    src.update({f"case_studies/inspection/{n}":h for n,h in inputs.items()})
    cand_rel=PARENTS["case_candidates_manifest_sha256"]
    cand_path=output_dir/cand_rel
    candidate=load_passed_manifest(cand_path)
    cand_hash=sha256_file(cand_path)
    if cand_hash!=selected["source_lineage"]["case_candidates_manifest_sha256"]:
        raise ValueError("F06 reference cohort lineage changed.")
    profile_name="case_player_profiles.csv"
    profiles=read_exact_artifact(cand_path.parent,candidate,profile_name)
    src[cand_rel]=cand_hash
    src[f"case_studies/candidates/{profile_name}"]=candidate["output_sha256"][profile_name]
    eff_rel=PARENTS["e02_player_profiles_sha256"]
    eff_path=output_dir/eff_rel
    e_hash=sha256_file(eff_path)
    if e_hash!=selected["source_lineage"]["e02_player_profiles_sha256"]:
        raise ValueError("F06 observed NFL effectiveness source changed.")
    eff=pd.read_csv(eff_path,float_precision="round_trip")
    src[eff_rel]=e_hash
    pair=tables["case_inspection_trait_pairs.csv"].loc[lambda d:d.candidate_id.eq(CANDIDATE_ID)]
    if len(pair)!=1:
        raise ValueError("F06 selected trait pair missing.")
    points,attempts,context,reference=build_f06_data(pair.iloc[0],profiles,tables["case_inspection_player_profiles.csv"],
        tables["case_combine_reconstructed_player_traits.csv"],tables["case_combine_recording_inventory.csv"],
        tables["case_inspection_actual_alignment.csv"],{d:tables[f"case_{d}_recording_features.csv"] for d in ("drop","wave","mirror")},eff)
    print("[PASS] F06 approved pair, eight recordings, 11-player reference ranks, raw metric summaries and NFL context.")
    print(points[["display_name","feature","value","percentile","recordings","event_count"]].round(3).to_string(index=False))
    print(context[["display_name","opportunities","games","actual_alignment","pressure_over_expected_pp"]].round(3).to_string(index=False))
    outputs={"F06_trait_profile.csv":points,"F06_recording_measurements.csv":attempts,
             "F06_nfl_context.csv":context,"F06_reference_group.csv":reference}
    hashes=export_figure(plot_f06(points,attempts,context,reference),folder,F06)
    for n,df in outputs.items():
        hashes[n]=_write_csv(folder,n,df)
    caption=pd.DataFrame([{"figure_id":"F06","evidence_id":"E03; E07","title":"Different movement traits, same NFL position",
        "png":F06+".png","pdf":F06+".pdf","module":"src.visualization.trait_figures:plot_f06","source_data":"; ".join(outputs),
        "caption_notes":"Approved 2024 IOL descriptive comparison. Within-class pre-draft IOL ranks are midranks (average ties), using 11 eligible study players, not all Combine entrants. Higher magnitude is not better. Both valid Drop attempts shown; one Wave and one Mirror each. Wave rate metrics are supported by only three and two detected lateral reversals. NFL outcome cards report full-cohort descriptive game-cross-fitted context POE, separate from trait ranks; each player's eligible first-second opportunities are all at center. Not a predictive or causal comparison.",
        "units":"yards; yards per second; yards per second squared; percentile; percentage points",
        "uncertainty":"Small selected reference group and sparse repetitions; descriptive point values, not reliability estimates."}])
    hashes["figure_inventory_09d.csv"]=_write_csv(folder,"figure_inventory_09d.csv",caption)
    if any(sha256_file(output_dir/k)!=v for k,v in src.items()) or verify_chain(data_dir,output_dir,folder)!=previous:
        raise ValueError("F06 sources changed during rendering.")
    finish(path,"09D",previous,src,hashes,"F06","E03; E07",[F06+".png",F06+".pdf",*outputs],
           "Descriptive selected comparison, not a scouting grade or prediction.")
    print(f"\n[PASS] F06 PNG + PDF, plot data, caption notes and fingerprints.\nExports: {folder}\nPASS: Step 09D. Review F06 before F07.")
    return True


def run_protocol_figure(data_dir,output_dir,folder):
    path=begin(output_dir,folder,"09E")
    previous=verify_chain(data_dir,output_dir,folder,"09D")
    print("[PASS] F01–F06 source and output fingerprints and publication style.")
    measures,coordinates,design=proposal_tables()
    if not measures.status.eq("Proposed; untested").all() or not coordinates.units.str.startswith("schematic").all():
        raise ValueError("F07 design must remain untested and schematic.")
    outputs={"F07_candidate_measurements.csv":measures,"F07_schematic_landmarks.csv":coordinates,
             "F07_protocol_design.csv":design}
    hashes=export_figure(plot_f07(),folder,F07)
    for n,df in outputs.items():
        hashes[n]=_write_csv(folder,n,df)
    caption=pd.DataFrame([{"figure_id":"F07","evidence_id":"E07","title":"Test movement against a position-specific task",
        "png":F07+".png","pdf":F07+".pdf","module":"src.visualization.protocol_figures:plot_f07","source_data":"; ".join(outputs),
        "caption_notes":"Proposed position-aware Mirror pilot motivated by descriptive NFL movement and limited transfer/prediction evidence. Schematic paths are authored illustrations, not observations. Candidate IOL and tackle corridors are deliberately uncalibrated. External cues and balanced repeated directions enable cue-to-response timing, task adherence and reversal support measurement. Pilot reliability, then independent future-class validation against physical and conventional baselines.",
        "units":"Schematic coordinates only; no physical dimensions, thresholds or calibrated score weights.",
        "uncertainty":"Proposed and untested; no empirical claim of benefit."}])
    hashes["figure_inventory_09e.csv"]=_write_csv(folder,"figure_inventory_09e.csv",caption)
    if verify_chain(data_dir,output_dir,folder,"09D")!=previous:
        raise ValueError("F07 parent figures changed during rendering.")
    finish(path,"09E",previous,{},hashes,"F07","E07",[F07+".png",F07+".pdf",*outputs],
           "Concept only: no data-derived geometry, calibrated scores or predictive benefit.",protocol_version=PROTOCOL_VERSION,empirically_validated=False)
    print(f"\n[PASS] F07 PNG + PDF, proposed measurements, schematic design and fingerprints.\nExports: {folder}\nPASS: Step 09E. All seven publication figures are ready for scientific and narrative review.")
    return True
