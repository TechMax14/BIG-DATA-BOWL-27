"""09G: accessible alternatives, always downstream of the frozen evidence."""
import json

import numpy as np
import pandas as pd

from src.analysis.publication_robustness import verify_09e, MANIFEST as ROBUST_MANIFEST, PRIMARY
from src.analysis.translation_stages import load_passed_manifest
from src.analysis.direct_effectiveness_stages import versions
from src.features.combine.stages import sha256_file
from src.modeling.predictive_validation_stages import read_exact_artifact
from src.visualization.nfl_stages import _write_csv
from src.visualization.protocol_figures import proposal_tables
from src.visualization.story_figures import (
    STORY_STYLE,F02,F06,F07,TRAIT_COPY,TRAITS,validate_f02,validate_f06,
    plot_story_f02,plot_story_f06,plot_story_f07,
)
from src.visualization.style import export_figure

MANIFEST="figure_manifest_09g.json"


def verify_09f(data_dir,output_dir):
    """Verify original figure chain, raw metadata and every 09F artifact."""
    parent=verify_09e(data_dir,output_dir)
    folder=output_dir/"figures/robustness"
    path=folder/ROBUST_MANIFEST
    digest=sha256_file(path)
    m=load_passed_manifest(path)
    if (m.get("stage")!="09F" or m.get("previous_figure_manifest_sha256")!=parent
        or m.get("original_figures_modified") is not False
        or m.get("sensitivity_not_causal") is not True):
        raise ValueError("09F scientific review lineage is incomplete or stale.")
    if sha256_file(data_dir/"player_play.csv")!=m["raw_player_play_sha256"]:
        raise ValueError("Raw player-play source changed since 09F.")
    for name,h in m["source_sha256"].items():
        if sha256_file(output_dir/name)!=h:
            raise ValueError(f"09F source changed: {name}")
    for name,h in m["output_sha256"].items():
        if sha256_file(folder/name)!=h:
            raise ValueError(f"09F output changed: {name}")
    if sha256_file(path)!=digest:
        raise ValueError("09F manifest changed during verification.")
    return m,digest


def same_table(a,b,label):
    """Verify original 09E proposed measurements and schematic coordinates."""
    if list(a.columns)!=list(b.columns) or a.shape!=b.shape:
        raise ValueError(f"{label} schema differs.")
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(b[col]):
            if not np.allclose(a[col],b[col],atol=1e-10,rtol=0,equal_nan=True):
                raise ValueError(f"{label} numeric value differs: {col}")
        elif not a[col].astype(str).eq(b[col].astype(str)).all():
            raise ValueError(f"{label} value differs: {col}")


def run_story_figures(data_dir,output_dir,folder):
    parent_folder=output_dir/"figures"
    robust_folder=parent_folder/"robustness"
    folder=folder.resolve()
    if folder!= (parent_folder/"storytelling").resolve() or (parent_folder/"storytelling").is_symlink():
        raise ValueError("09G writes only to the separate storytelling subfolder.")
    path=folder/MANIFEST
    if path.is_symlink():
        raise ValueError("Unsafe 09G manifest path.")
    path.write_text(json.dumps({"stage":"09G","passed":False}),encoding="utf-8")
    robust,parent_hash=verify_09f(data_dir,output_dir)
    print("[PASS] F01–F07 and complete 09F scientific source/output lineage verified.")
    sources={f"figures/robustness/{ROBUST_MANIFEST}":parent_hash}
    def read_stage(stage,name):
        name_m=f"figure_manifest_{stage}.json"
        manifest=load_passed_manifest(parent_folder/name_m)
        sources[f"figures/{name_m}"]=sha256_file(parent_folder/name_m)
        df=read_exact_artifact(parent_folder,manifest,name)
        sources[f"figures/{name}"]=manifest["output_sha256"][name]
        return df
    def read_robust(name):
        df=read_exact_artifact(robust_folder,robust,name)
        sources[f"figures/robustness/{name}"]=robust["output_sha256"][name]
        return df
    cells=read_stage("09a","F02_plot_data.csv")
    contrasts=validate_f02(cells,read_robust("F02_robustness_contrasts.csv"))
    robust_cells=read_robust("F02_robustness_cells.csv")
    keys=["depth_group","lateral_group"]
    original=robust_cells.loc[robust_cells.model.eq(PRIMARY)]
    compare=cells.merge(original,on=keys,validate="one_to_one",suffixes=("","_refit"))
    if len(compare)!=9 or not np.allclose(compare.standardized_pressure_pct,compare.standardized_pressure_pct_refit,atol=1e-6,rtol=0) or not compare.opportunities.eq(compare.opportunities_refit).all():
        raise ValueError("09F independently refitted cells differ from F02.")
    print("[PASS] F02 original nine-cell estimates and three 09F clustered contrasts.")
    points=read_stage("09d","F06_trait_profile.csv")
    attempts=read_stage("09d","F06_recording_measurements.csv")
    context=read_stage("09d","F06_nfl_context.csv")
    reference=read_stage("09d","F06_reference_group.csv")
    validate_f06(points,attempts,context)
    if len(reference)!=44 or reference.nfl_id.nunique()!=11:
        raise ValueError("F06 reference stratum differs from the verified 11 players.")
    print("[PASS] F06 verified player profiles, recording support and observed NFL context.")
    names=["F07_candidate_measurements.csv","F07_schematic_landmarks.csv","F07_protocol_design.csv"]
    verified=[read_stage("09e",n) for n in names]
    for a,b,n in zip(verified,proposal_tables(),names):
        same_table(a,b,n)
    print("[PASS] F07 proposal unchanged: illustrative geometry, no calibrated grade or prediction.")
    outputs={}
    for name,fig in [(F02,plot_story_f02(cells,contrasts)),
                     (F06,plot_story_f06(points,attempts,context)),(F07,plot_story_f07())]:
        outputs.update(export_figure(fig,folder,name))
    # Explicit display data and editorial meaning, so no numbers or glyphs
    # need to be interpreted from raster pixels.
    r=contrasts.iloc[0]
    dots=pd.DataFrame([dict(profile="Low depth / high lateral",rate_pct=r.low_depth_high_lateral_pct,
                            schematic_endpoint_x=8.1,schematic_endpoint_y=2.1),
                       dict(profile="High depth / low lateral",rate_pct=r.high_depth_low_lateral_pct,
                            schematic_endpoint_x=4.9,schematic_endpoint_y=5.1)])
    dots["rounded_colored_dots"]=np.floor(dots.rate_pct+.5).astype(int)
    dots["dot_total"]=100;dots["schematic_start_x"]=4.4;dots["schematic_start_y"]=1.05
    dots["interpretation"]="Rounded model estimated rate, not observed events; paths are schematic, not yards."
    film=pd.DataFrame([dict(feature=feature,label=label,plain_language=meaning,
                           unit=unit,film_question=q,interpretation="Question for review, not an inferred skill or grade")
                       for feature,(label,meaning,unit,q) in zip(TRAITS,TRAIT_COPY)])
    inventory=pd.DataFrame([
        dict(figure_id="F02",alternative=F02+".png",pdf=F02+".pdf",
             claim="Two contrasting early movement profiles have substantially different context-standardized pressure probabilities.",
             source_data="F02_story_cells.csv; F02_story_contrasts.csv; F02_story_schematics.csv",
             limitations="Observational, not causal; scheme/assignment unobserved; dots are rounded rates, field paths schematic; conditional pointwise intervals."),
        dict(figure_id="F06",alternative=F06+".png",pdf=F06+".pdf",
             claim="Selected players have different measured Combine traits and both have below-expected NFL pressure.",
             source_data="F06_story_traits.csv; F06_story_recordings.csv; F06_story_nfl_context.csv; F06_story_film_questions.csv",
             limitations="Descriptive selected comparison; sparse attempts and wave reversals. Film prompts are questions, not measured technique. No score or player projection."),
        dict(figure_id="F07",alternative=F07+".png",pdf=F07+".pdf",
             claim="Pilot a position-aware, externally cued non-contact movement assessment.",
             source_data="F07_story_measurements.csv; F07_story_schematic_landmarks.csv; F07_story_protocol_design.csv",
             limitations="Untested candidate design; schematic not yards. No calibrated geometry, cutoffs, weights or predictive benefit."),
    ])
    tables={"F02_story_cells.csv":cells,"F02_story_contrasts.csv":contrasts,"F02_story_schematics.csv":dots,
            "F06_story_traits.csv":points,"F06_story_recordings.csv":attempts,
            "F06_story_nfl_context.csv":context,"F06_story_film_questions.csv":film,
            "F07_story_measurements.csv":verified[0],"F07_story_schematic_landmarks.csv":verified[1],
            "F07_story_protocol_design.csv":verified[2],"figure_inventory_09g.csv":inventory}
    outputs.update({name:_write_csv(folder,name,table) for name,table in tables.items()})
    if any(sha256_file(output_dir/name)!=h for name,h in sources.items()) or verify_09f(data_dir,output_dir)[1]!=parent_hash:
        raise ValueError("Scientific sources changed while rendering.")
    path.write_text(json.dumps({"stage":"09G","passed":True,"versions":versions(),
        "style":STORY_STYLE,"previous_robustness_manifest_sha256":parent_hash,
        "source_sha256":sources,"output_sha256":outputs,"figures":["F02","F06","F07"],
        "original_figures_modified":False,"new_empirical_analysis":False,
        "proposal_empirically_validated":False},indent=2)+"\n",encoding="utf-8")
    print("\n"+inventory[["figure_id","alternative"]].to_string(index=False))
    print(f"\n[PASS] Three football-first PNG/PDF alternatives, display data, captions and fingerprints.\nExports: {folder}")
    print("PASS: Step 09G. Review the three alternatives before submission assembly.")
    return True
