"""Verified downstream positional-demand stage; no raw-tracking scan or refit."""
import json
import tempfile
from pathlib import Path

import pandas as pd

from config import POSITIONAL_DEMAND_CONFIG as CFG
from src.analysis.direct_effectiveness_stages import versions
from src.analysis.publication_robustness import extract_context, BASE, MANIFEST as ROBUST_MANIFEST
from src.analysis.translation_stages import load_passed_manifest
from src.features.combine.stages import sha256_file
from src.features.nfl.stages import _source_signature
from src.submission.assembly import verify_story, MANIFEST as V1_MANIFEST
from src.analysis import positional_demand as pdemand

SUBDIR = "analysis/positional_demand_v2"
MANIFEST = "positional_demand_manifest_11b.json"
CACHE = "features/nfl/nfl_movement_cache_manifest.json"
ROBUST = "figures/robustness/" + ROBUST_MANIFEST
V1 = "submission/v1/" + V1_MANIFEST
TABLES = [
    "positional_window_coverage.csv", "positional_slice_coverage.csv",
    "positional_distributions.csv", "positional_player_support.csv",
    "positional_within_player.csv", "positional_within_player_summary.csv",
    "positional_paired_player_summary.csv", "positional_joint_overlap.csv",
    "positional_joint_grid.csv", "positional_primary_contrasts.csv",
    "positional_app_rationale.csv",
]
FIGURES = ["positional_demand_review.png", "positional_demand_review.pdf"]
OUTPUTS = TABLES + FIGURES + ["positional_demand_config.json", "positional_demand_README.md"]


def verify_hashes(root, mapping, label):
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Missing {label} artifact hashes.")
    for rel, digest in mapping.items():
        p = root / rel
        if not p.resolve().is_relative_to(root.resolve()) or not p.is_file() or sha256_file(p) != digest:
            raise ValueError(f"{label} artifact changed or unavailable: {rel}.")


def verify_inputs(data_dir, output_dir):
    """Require approved Step 10 plus unchanged 09F, cache, raw metadata and source signatures."""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    signature = _source_signature(data_dir)
    paths = {rel:output_dir/rel for rel in (BASE,CACHE,ROBUST,V1)}
    before = {rel:sha256_file(p) for rel,p in paths.items()}
    raw = data_dir/"player_play.csv"
    raw_hash = sha256_file(raw)
    cache = json.loads(paths[CACHE].read_text(encoding="utf-8"))
    if cache.get("feature_csv_sha256") != before[BASE] or cache.get("tracking_source_signature") != signature:
        raise ValueError("Movement cache fingerprint or raw tracking size/mtime changed. Stop for review.")
    m = load_passed_manifest(paths[V1])
    r = load_passed_manifest(paths[ROBUST])
    if (m.get("stage")!="10" or m.get("original_figures_modified") is not False
        or m.get("new_empirical_analysis") is not False
        or m.get("source_sha256",{}).get(ROBUST)!=before[ROBUST]
        or r.get("stage")!="09F" or r.get("source_sha256",{}).get(BASE)!=before[BASE]
        or r.get("raw_player_play_sha256")!=raw_hash):
        raise ValueError("Step 10 / 09F / movement-cache lineage changed or incomplete.")
    story_hash = verify_story(data_dir, output_dir)
    if m.get("previous_story_manifest_sha256")!=story_hash:
        raise ValueError("Step 10 story lineage changed.")
    verify_hashes(output_dir,m.get("source_sha256"),"Step 10 source")
    verify_hashes(paths[V1].parent,m.get("output_sha256"),"Step 10 output")
    if ({rel:sha256_file(p) for rel,p in paths.items()}!=before
        or sha256_file(raw)!=raw_hash or _source_signature(data_dir)!=signature):
        raise ValueError("An input changed during verification.")
    return dict(source_sha256=before, raw_player_play_sha256=raw_hash,
                tracking_source_signature=signature, previous_story_manifest_sha256=story_hash)


def check_destination(output_dir, folder):
    """Only write separate 11B artifacts; no redirected paths or unrelated files."""
    target=output_dir/SUBDIR
    if folder.resolve()!=target.resolve() or any(p.is_symlink() for p in [target,target.parent]):
        raise ValueError("Step 11B writes only to analysis/positional_demand_v2.")
    if folder.exists():
        for p in folder.iterdir():
            if p.name not in OUTPUTS+[MANIFEST] or p.is_symlink() or not p.is_file():
                raise ValueError(f"Unexpected or unsafe audit output: {p.name}. Preserve it and review.")
    folder.mkdir(parents=True, exist_ok=True)


def rationale():
    """Do not encode a post-result cutoff or automatically approve geometry."""
    return pd.DataFrame([
        dict(task_question="Assigned depth",evidence="Physical signed depth distributions, contexts and player-weighted contrast",
             interpretation="Compare distributions and overlap; negative depth means movement in the offense’s direction of advance relative to snap position; not a target.",
             pilot_action="Review shared vs candidate positional depth tasks with coaches; no outcome-selected dimension."),
        dict(task_question="Lateral space and speed",evidence="P90 lateral speed, total lateral travel, absolute endpoint offset and joint overlap",
             interpretation="Speed is not width; travel is cumulative, endpoint is not maximum excursion.",
             pilot_action="Pilot corridor geometry and tracking measures; do not assign width from speed or endpoint."),
        dict(task_question="Context and flexibility",evidence="Formation and yards-to-go strata, player-specific IQR and paired position support",
             interpretation="Observed actual alignments and contexts; assignments, stance, technique and defender unknown.",
             pilot_action="If overlap dominates, prioritize common task with coach-controlled variation; sparse contrasts remain unresolved."),
        dict(task_question="Response and repeatability",evidence="Existing sparse drill repetitions and lack of synchronized cue logs",
             interpretation="NFL movement variability is not drill measurement reliability or coachability.",
             pilot_action="Balanced randomized cue trials and repeat session; separately report athlete-choice retest."),
        dict(task_question="Validation",evidence="Frozen V1 findings; never-performed APP",
             interpretation="No causal effect, validated score or prediction benefit from this audit.",
             pilot_action="Coach-led feasibility/reliability first; independent class comparison against existing drills and conventional baseline."),
    ])


def render_review(dist, coverage, dest):
    """Review diagnostic only; eventual V2 figure number assigned in editorial order."""
    from src.visualization.style import publication_context, plt, INK, MUTED, GRID, TEAL, BLUE, SLATE
    positions=CFG["positions"]; metrics=CFG["primary_metrics"]+CFG["secondary_metrics"]
    colors={"C":TEAL,"G":BLUE,"T":SLATE}
    labels=["Signed retreat depth (yd)","Fast lateral movement (yd/s; P90)",
            "Total lateral travel (yd)","Absolute lateral endpoint offset (yd)"]
    all_d=dist.loc[dist.slice_type.eq("all")]
    cov=coverage.loc[coverage.slice_type.eq("all")].set_index("position")
    with publication_context():
        fig, axes=plt.subplots(2,2,figsize=(12.2,8.2))
        fig.suptitle("How does first-second movement vary by alignment?", x=.06,y=.97,ha="left",
                     fontsize=20,fontweight="bold",color=INK)
        fig.text(.06,.899,"First-second observed movement | actual C/G/T | review diagnostic, not a drill target",
                 fontsize=11,color=MUTED)
        for ax,m,label in zip(axes.flat,metrics,labels):
            for j,pos in enumerate(positions):
                a=all_d.loc[all_d.position.eq(pos)&all_d.metric.eq(m)&all_d.weighting.eq("player_balanced")].iloc[0]
                b=all_d.loc[all_d.position.eq(pos)&all_d.metric.eq(m)&all_d.weighting.eq("opportunity")].iloc[0]
                if a.support_status=="ADEQUATE":
                    ax.hlines(j,a.q10,a.q90,color=colors[pos],lw=1.7)
                    ax.hlines(j,a.q25,a.q75,color=colors[pos],lw=9,alpha=.65)
                    ax.plot(a["median"],j,"o",color=colors[pos],ms=8,markeredgecolor="white")
                    ax.plot(b["median"],j+.15,"D",color=INK,ms=4)
                else:
                    ax.text(.03,j,"Insufficient support",transform=ax.get_yaxis_transform(),color=MUTED)
            ax.set_title(label,loc="left",fontweight="bold")
            ax.set_yticks(range(3),[f"{p}  •  {cov.loc[p,'players']} players" for p in positions])
            ax.set_ylim(2.55,-.5)
            ax.grid(axis="x",color=GRID,alpha=.8)
            ax.set_axisbelow(True)
            if m!=metrics[0]:
                ax.set_xlim(left=0)
            if m==metrics[0]:
                ax.axvline(0,color=MUTED,ls="--",lw=.8)
            for sp in ("top","right","left"):
                ax.spines[sp].set_visible(False)
        fig.subplots_adjust(left=.16,right=.965,bottom=.18,top=.84,wspace=.42,hspace=.46)
        fig.text(.06,.10,"Line = middle 80%   |   Thick bar = middle 50%   |   Circle = median (equal player weights)   |   Diamond = opportunity median",
                 fontsize=10,color=INK)
        fig.text(.06,.055,"Ranges describe observations, not confidence intervals. Players may appear at multiple alignments. "
                 "Assignment and defender context unknown; proposed corridor dimensions not inferred.",
                 fontsize=9,color=MUTED,wrap=True)
        for ext in ("png","pdf"):
            fig.savefig(dest/f"positional_demand_review.{ext}",dpi=200,bbox_inches="tight")
        plt.close(fig)


README = """# Step 11B — positional movement demands (review outputs)

Observed signed retreat depth and P90 absolute lateral velocity are the primary metrics.
Secondary measures: lateral travel (cumulative) and absolute lateral offset at 1 second
(not maximum excursion). Primary cohort matches F02; pressure is only checked for
lineage/eligibility, not modeled. Separate formation and yards-to-go comparisons
are descriptive, with unknowns kept; one-recorded-rusher subset is post-snap.
No assignment, scheme, defender movement, stance, contact, or technique inferred.

The distributions use inverse empirical CDF quantiles (10/25/50/75/90), with
opportunity weighting and equal total weight per player within each slice/position.
No smoothing, new bins for pressure, optimal thresholds, or test dimensions.
Sparse/empty rows are exported and flagged; thresholds are reporting conventions.
A separately labeled supported player-position sensitivity (>=30 opportunities and
>=3 games) checks whether rare secondary-alignment appearances dominate the equal-
player comparison. Per-player within-position IQRs are summarized only from >=30 opportunities and
>=3 games; paired contrasts condition on support in both observed alignments.
Within-player variation does not measure drill reliability. Players can overlap
across positions and multiple games; counts must not be added as independent samples.

Pairwise all-context primary median contrasts use a fixed-seed crossed player/game
bootstrap with independent cluster multiplicities multiplied at intersections and
player-balanced exposure recomputed within each position in each draw.
95% intervals are pointwise and conditional on observed cohort/support; not
simultaneous intervals or causal effects. Sparse slices have no interval.
No p-values or context-model search. Joint overlap uses sum of minimum normalized
bin masses on zero-origin 0.5 yd × 0.5 yd/s cells plus 0.25/1.0 width sensitivity;
descriptive and grid-dependent, not a percent of players, yards or optimal corridor.

The PNG/PDF is an analytical review preview, not the final V2 figure.
Review positional differences, overlap, uncertainty and context/sparse support
before deciding whether separate APP tasks are motivated. No automated geometry
or decision threshold; coach-led pilot required even if differences appear clear.
"""


def run_positional_demand(data_dir, output_dir, folder):
    data_dir,output_dir,folder=map(Path,(data_dir,output_dir,folder))
    check_destination(output_dir,folder)
    source=verify_inputs(data_dir,output_dir)
    print("[PASS] Unchanged V1, 09F, movement cache and source signatures. No tracking scan or refit.")
    features=pd.read_csv(output_dir/BASE,low_memory=False)
    primary=pdemand.check_population(features)
    print(f"[PASS] {len(primary):,} first-second opportunities, {int(primary.pressure_flag.sum()):,} pressures, {primary.nfl_id.nunique()} players, {primary.game_id.nunique()} games.")
    join=extract_context(data_dir/"player_play.csv",primary)
    if len(join)!=len(primary):
        raise ValueError("Context join changed population.")
    d=pdemand.add_context(join)
    print("[PASS] Exact player-play context join. Descriptive analysis only.")
    wc=pdemand.window_coverage(features,primary)
    coverage,dist=pdemand.distribution_tables(d)
    for kind,levels in [("formation",CFG["formation_levels"]),("distance",CFG["distance_levels"])]:
        s=coverage.loc[coverage.slice_type.eq(kind)]
        if set(s.slice_level)!=set(levels) or s.opportunities.sum()!=len(d):
            raise ValueError(f"Context partition lost opportunities: {kind}.")
    sup,players,variation,paired=pdemand.player_variation(d)
    overlap,grid=pdemand.joint_overlap(d)
    contrasts=pdemand.primary_contrasts(d)
    tables=dict(zip(TABLES,[wc,coverage,dist,sup,players,variation,paired,overlap,grid,contrasts,rationale()]))
    with tempfile.TemporaryDirectory(prefix=".11b-",dir=folder) as tmp:
        dest=Path(tmp)
        for name,table in tables.items():
            table.to_csv(dest/name,index=False)
        (dest/"positional_demand_config.json").write_text(json.dumps(CFG,indent=2)+"\n",encoding="utf-8")
        (dest/"positional_demand_README.md").write_text(README,encoding="utf-8")
        render_review(dist,coverage,dest)
        hashes={name:sha256_file(dest/name) for name in OUTPUTS}
        if verify_inputs(data_dir,output_dir)!=source:
            raise ValueError("Upstream input changed during audit. Nothing published.")
        # New stage only. Mark failed during local installation so no partial output is trusted.
        (folder/MANIFEST).write_text(json.dumps({"stage":"11B","passed":False}),encoding="utf-8")
        for name in OUTPUTS:
            (dest/name).replace(folder/name)
        if any(sha256_file(folder/name)!=h for name,h in hashes.items()):
            raise ValueError("Audit output changed during installation.")
        (folder/MANIFEST).write_text(json.dumps(dict(stage="11B",passed=True,versions=versions(),
            config=CFG,**source,output_sha256=hashes,tracking_rescan=False,outcome_model_fit=False,
            original_figures_modified=False,proposal_empirically_validated=False,
            final_figure_number_assigned=False),indent=2)+"\n",encoding="utf-8")
    print("\nPRIMARY POSITIONAL SUPPORT")
    print(wc.to_string(index=False))
    print("\nPRIMARY DISTRIBUTIONS — PLAYER BALANCED")
    print(dist.loc[dist.slice_type.eq("all")&dist.weighting.eq("player_balanced"),[
        "position","metric","players","opportunities","q10","q25","median","q75","q90","support_status"]].round(3).to_string(index=False))
    print("\nPAIRWISE PRIMARY MEDIAN CONTRASTS — B MINUS A")
    print(contrasts.round(3).to_string(index=False))
    print(f"\nExports: {folder}\nPASS: Step 11B positional-demand audit. Review before final V2 visuals/APP protocol.")
    return True
