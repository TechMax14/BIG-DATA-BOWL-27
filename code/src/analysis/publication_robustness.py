"""09F: bounded, supplementary NFL joint-profile robustness, not a causal analysis.

The independent saturated-cell logistic parameterization spans the same design
as the original depth*lateral GLM. Two-way cluster sandwich uses the same
finite-cluster corrections as statsmodels' default cluster covariance.
Inference conditions on the original movement bins and reference population.
"""
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from config import PLAYER_PLAY_KEYS, PROFILE_LEVELS, WINDOW_ANCHORS, PUBLICATION_STYLE
from src.analysis.nfl_joint import prepare_primary, prepare_joint, summarize_joint_profiles
from src.analysis.translation_stages import load_passed_manifest
from src.analysis.direct_effectiveness_stages import versions
from src.data_validation import require_unique_keys
from src.features.combine.stages import sha256_file
from src.visualization.final_figure_stages import verify_chain
from src.visualization.nfl_stages import _write_csv

MANIFEST = "figure_robustness_manifest_09f.json"
BASE = "features/nfl/nfl_movement_opportunity_features.csv"
STD = "analysis/effectiveness/joint_movement_standardized_profiles.csv"
OBS = "analysis/effectiveness/joint_movement_observed_profiles.csv"
CONTRASTS = "analysis/effectiveness/joint_movement_profile_contrasts.csv"
SELECTION = "case_studies/selection/case_publication_selection.csv"
CASE_CONTEXT = "case_studies/inspection/case_nfl_context.csv"
KEYS = list(PLAYER_PLAY_KEYS)
CORE = ["lined_up_position", "formation_model", "season"]
EXTRA = ["down_model", "distance_model", "receiver_model"]
RAW_CHECK = ["lined_up_position", "offense_formation", "pass_rushers_encountered", "pressure_allowed"]
RAW_CONTEXT = ["down", "yards_to_go", "receiver_alignment"]
CELLS = [(a,b) for a in PROFILE_LEVELS for b in PROFILE_LEVELS]
PRIMARY = "Original joint interaction"
EXPANDED = "Added pre-snap context"
SINGLE = "Added context, one recorded rusher"
CI_NOTE = ("Pointwise normal delta-method 95% intervals, two-way player/game clustered; "
           "conditional on existing movement bins, observed context mix and selected cohort. "
           "Not simultaneous, prospective, causal, or adjusted for unobserved protection scheme.")


def verify_09e(data_dir, output_dir):
    folder = output_dir / "figures"
    previous = verify_chain(data_dir, output_dir, folder, "09D")
    path = folder / "figure_manifest_09e.json"
    digest = sha256_file(path)
    m = load_passed_manifest(path)
    if (m.get("stage") != "09E" or m.get("style") != PUBLICATION_STYLE
        or m.get("previous_figure_manifest_sha256") != previous
        or set(m.get("figures", {})) != {"F07"} or m.get("empirically_validated") is not False):
        raise ValueError("09E publication lineage is incomplete or changed.")
    for name, h in m["output_sha256"].items():
        if sha256_file(folder / name) != h:
            raise ValueError(f"09E output changed: {name}")
    for name,h in m["source_sha256"].items():
        if sha256_file(output_dir/name) != h:
            raise ValueError(f"09E source changed: {name}")
    if sha256_file(path) != digest:
        raise ValueError("09E manifest changed during verification.")
    return digest


def extract_context(path, primary, chunksize=250_000):
    """Read only metadata for the exact primary player-play keys, never tracking."""
    require_unique_keys(primary, KEYS, "Primary opportunity features")
    keys = pd.MultiIndex.from_frame(primary[KEYS])
    pieces = []
    for chunk in pd.read_csv(path, usecols=KEYS+RAW_CHECK+RAW_CONTEXT,
                             chunksize=chunksize, low_memory=False):
        chosen = chunk.loc[pd.MultiIndex.from_frame(chunk[KEYS]).isin(keys)]
        if len(chosen):
            pieces.append(chosen)
    if not pieces:
        raise ValueError("No primary opportunities matched player_play.csv.")
    meta = pd.concat(pieces, ignore_index=True)
    require_unique_keys(meta, KEYS, "Matched source metadata")
    if len(meta) != len(primary):
        raise ValueError(f"Metadata match incomplete: {len(meta):,}/{len(primary):,}")
    joined = primary.merge(meta, on=KEYS, how="left", validate="one_to_one",
                           suffixes=("", "_raw"), indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("Unmatched player-play keys.")
    for col in RAW_CHECK[:-1]:
        a, b = joined[col], joined[col+"_raw"]
        if not (a.eq(b) | (a.isna() & b.isna())).fillna(False).all():
            raise ValueError(f"Raw metadata disagrees with production feature cache: {col}.")
    p = joined.pressure_allowed.astype(str).str.strip().str.lower().map(
        {"true":1,"false":0,"1":1,"0":0,"1.0":1,"0.0":0})
    if not p.eq(joined.pressure_flag).all():
        raise ValueError("Raw pressure labels differ from primary production features.")
    return joined.drop(columns=["_merge","pressure_allowed"]+[c+"_raw" for c in RAW_CHECK[:-1]])


def context_groups(data):
    """Fixed bins; rare categories pooled without consulting outcomes."""
    d = data.copy()
    down = pd.to_numeric(d.down, errors="coerce")
    dist = pd.to_numeric(d.yards_to_go, errors="coerce")
    recv = d.receiver_alignment.astype("string").str.strip().str.upper().replace("", pd.NA)
    d["down_model"] = down.map({1:"1",2:"2",3:"3",4:"4"}).fillna("UNKNOWN")
    d["distance_model"] = pd.cut(dist.where(dist.ge(0)), [-.00001,3,6,10,np.inf],
                                 labels=["0-3","4-6","7-10","11+"]).astype("string").fillna("UNKNOWN")
    d["receiver_model"] = recv.fillna("UNKNOWN")
    # Retain every opportunity (including missing context). Pool small levels
    # using counts only, consistently in the full and one-rusher populations.
    coverage=[]
    for raw, col in zip(RAW_CONTEXT, EXTRA):
        counts = d[col].value_counts()
        missing = int(d[col].eq("UNKNOWN").sum())
        rare = list(counts[counts < 100].index)
        # If the pooled level itself would be tiny, use the modal level as
        # a deterministic fallback (reported in coverage). This avoids a
        # near-empty dummy and never uses pressure outcomes.
        fallback = "OTHER_OR_SPARSE"
        if rare and counts.loc[rare].sum() < 100:
            fallback = str(counts.idxmax())
        d[col] = d[col].replace(rare, fallback).astype(str)
        for level, n in d[col].value_counts().items():
            coverage.append(dict(field=raw, modeled_field=col, level=level,
                                 opportunities=int(n), missing_or_invalid_total=missing,
                                 pooled_levels="; ".join(map(str, rare)), pooled_into=fallback if rare else ""))
    return d, pd.DataFrame(coverage)


def design(data, columns):
    """Fixed context dummy matrix plus eight saturated profile indicators."""
    context = pd.get_dummies(data[columns].astype(str), drop_first=True, dtype=float).to_numpy()
    def matrix(depth, lateral):
        return np.column_stack([np.ones(len(data)), context,
            *[(depth == a) & (lateral == b) for a,b in CELLS[1:]]])
    return matrix


def fit_logit(X, y, players, games):
    """IRLS and independent two-way clustered covariance, no penalization."""
    if len(np.unique(y)) != 2 or not np.isfinite(X).all() or np.linalg.matrix_rank(X)!=X.shape[1]:
        raise ValueError("Model design is invalid or rank deficient.")
    b=np.zeros(X.shape[1])
    for i in range(100):
        p=expit(X@b)
        h=X.T@(X*(p*(1-p))[:,None])
        step=np.linalg.solve(h,X.T@(y-p))
        # Backtracking protects against separation or overly large Newton steps.
        ll=np.sum(y*(X@b)-np.logaddexp(0,X@b))
        scale=1.
        while scale > 2**-20:
            trial=b+scale*step
            eta=X@trial
            if np.sum(y*eta-np.logaddexp(0,eta)) >= ll-1e-8:
                break
            scale/=2
        if scale <= 2**-20:
            raise ValueError("Newton line search failed.")
        b=trial
        if np.max(np.abs(scale*step))<1e-9:
            break
    else:
        raise ValueError("Logistic model failed to converge.")
    p=expit(X@b); w=p*(1-p); h=X.T@(X*w[:,None])
    score=X*(y-p)[:,None]
    max_score=float(np.max(np.abs(score.sum(axis=0))))
    if max_score>1e-5 or np.max(np.abs(b))>30 or not np.isfinite(h).all():
        raise ValueError("Model convergence or separation requires review.")
    inv=np.linalg.inv(h)
    def cluster_meat(ids):
        codes=pd.factorize(ids)[0]
        if np.any(codes<0):
            raise ValueError("Missing cluster identity.")
        G=int(codes.max()+1)
        if G<2 or len(y)<=X.shape[1]:
            raise ValueError("Insufficient cluster or observation support.")
        sums=np.zeros((G,X.shape[1]))
        np.add.at(sums,codes,score)
        return sums.T@sums * G/(G-1) * (len(y)-1)/(len(y)-X.shape[1])
    pairs=pd.MultiIndex.from_arrays([players,games])
    cov=inv@(cluster_meat(players)+cluster_meat(games)-cluster_meat(pairs))@inv
    cov=(cov+cov.T)/2
    if not np.isfinite(cov).all():
        raise ValueError("Cluster covariance non-finite.")
    return b,cov,dict(iterations=i+1, parameters=X.shape[1], max_abs_score=max_score,
                      covariance_min_eigenvalue=float(np.linalg.eigvalsh(cov).min()),
                      hessian_condition_number=float(np.linalg.cond(h)))


def interval(value, gradient, covariance):
    var=float(gradient@covariance@gradient)
    if not np.isfinite(var) or var<=0:
        # Never coerce a nonpositive estimated variance to zero.
        return np.nan,np.nan,np.nan,"UNAVAILABLE_NONPOSITIVE_VARIANCE"
    se=np.sqrt(var)
    return se,value-1.95996398454*se,value+1.95996398454*se,"AVAILABLE"


def estimate(data, name, columns):
    matrix=design(data,columns)
    X=matrix(data.depth_group,data.lateral_group)
    b,cov,diag=fit_logit(X,data.pressure_flag.to_numpy(float),data.nfl_id,data.game_id)
    rows=[]; gradients={}
    for a,c in CELLS:
        z=matrix(np.repeat(a,len(data)),np.repeat(c,len(data)))
        p=expit(z@b)
        value=100*p.mean()
        g=100*np.mean(z*(p*(1-p))[:,None],axis=0)
        gradients[a,c]=g
        observed=data.loc[data.depth_group.eq(a)&data.lateral_group.eq(c)]
        se,lo,hi,status=interval(value,g,cov)
        rows.append(dict(model=name,depth_group=a,lateral_group=c,
                         standardized_pressure_pct=value,se_pp=se,ci_lower_pct=lo,ci_upper_pct=hi,
                         interval_status=status,opportunities=len(observed),
                         pressures=int(observed.pressure_flag.sum()),players=observed.nfl_id.nunique()))
    table=pd.DataFrame(rows)
    rates=table.set_index(["depth_group","lateral_group"]).standardized_pressure_pct
    low=rates.loc["Low","High"]; high=rates.loc["High","Low"]
    spread=high-low
    se,lo,hi,status=interval(spread,gradients["High","Low"]-gradients["Low","High"],cov)
    contrast=dict(model=name,opportunities=len(data),pressures=int(data.pressure_flag.sum()),
                  players=data.nfl_id.nunique(),games=data.game_id.nunique(),
                  low_depth_high_lateral_pct=low,high_depth_low_lateral_pct=high,
                  joint_profile_spread_pp=spread,se_pp=se,ci_lower_pp=lo,ci_upper_pp=hi,
                  interval_status=status,context_fields="; ".join(columns),
                  all_cells_sufficient_support=bool(summarize_joint_profiles(data).sufficient_support.all()))
    return table,contrast,dict(model=name,**diag)


def verify_replay(table, reference):
    ref=reference.loc[reference.model.eq("Joint interaction")&reference.position.eq("All")]
    keys=["depth_group","lateral_group"]
    x=table.merge(ref, on=keys, validate="one_to_one", suffixes=("","_original"))
    if len(x)!=9 or len(ref)!=9 or len(table)!=9:
        raise ValueError("Nine-cell reference is missing or duplicated.")
    error=x.standardized_pressure_pct-x.standardized_pressure_pct_original
    if not np.allclose(error,0,atol=1e-6,rtol=0):
        raise ValueError(f"Original model replay differs: max {max(abs(error)):.8f} pp.")
    for a,b in [("opportunities","observed_opportunities"),("pressures","observed_pressures"),("players","observed_players")]:
        if not x[a].eq(x[b]).all():
            raise ValueError(f"Original model replay support differs: {a}.")
    return x[keys+["standardized_pressure_pct","standardized_pressure_pct_original"]].assign(
        difference_pp=error,status="PASS")


def review_cases(selection, contexts, joined):
    """Replay the approved opening case and two counterexamples against cohort."""
    cases=selection.loc[selection.figure.eq("F01") | selection.disposition.eq("counterexample")]
    if len(cases)!=3 or cases.disposition.eq("counterexample").sum()!=2:
        raise ValueError("Expected approved F01 and two counterexamples.")
    rows=[]
    for case in cases.itertuples(index=False):
        subset=contexts.loc[contexts.candidate_id.eq(case.case_id)]
        if len(subset)!=2 or set(subset.side)!={"clean","pressure"}:
            raise ValueError(f"Invalid case context: {case.case_id}")
        ident=json.loads(case.identity_json)
        for ctx in subset.itertuples(index=False):
            if (ctx.game_id!=ident[ctx.side+"_game_id"] or ctx.play_id!=ident[ctx.side+"_play_id"]
                or ctx.nfl_id!=ident["nfl_id"]):
                raise ValueError("Approved case identity differs.")
            values=joined.loc[joined.game_id.eq(ctx.game_id)&joined.play_id.eq(ctx.play_id)
                              &joined.nfl_id.eq(ctx.nfl_id)]
            if len(values)!=1:
                raise ValueError("Approved case not unique in verified cohort.")
            row=values.iloc[0]
            profile=f"{row.depth_group}/{row.lateral_group}"
            if (profile!=ctx.joint_profile or int(row.pressure_flag)!=int(ctx.side=="pressure")
                or not np.allclose([row.nfl_1s_depth_gain,row.nfl_1s_lateral_p90_abs_velocity],
                                   [ctx.nfl_1s_depth_gain,ctx.nfl_1s_lateral_p90_abs_velocity],
                                   atol=1e-6,rtol=1e-6)):
                raise ValueError("Approved case movement/outcome differs.")
            rows.append(dict(case_id=case.case_id,disposition=case.disposition,
                    display_name=ctx.display_name,side=ctx.side,game_id=ctx.game_id,play_id=ctx.play_id,
                    nfl_id=ctx.nfl_id,joint_profile=profile,pressure_flag=int(row.pressure_flag),
                    depth_yd=row.nfl_1s_depth_gain,lateral_p90_yd_s=row.nfl_1s_lateral_p90_abs_velocity,
                    down=row.down,yards_to_go=row.yards_to_go,receiver_alignment=row.receiver_alignment,
                    dropback_duration_s=ctx.dropback_duration,caveat=case.caveat))
        if case.disposition=="counterexample" and subset.joint_profile.nunique()!=1:
            raise ValueError("Counterexample does not share the categorized movement profile.")
    return pd.DataFrame(rows)


def run_publication_robustness(data_dir,output_dir,folder):
    path=folder/MANIFEST
    if folder.is_symlink() or path.is_symlink():
        raise ValueError("Unsafe robustness output path.")
    path.write_text(json.dumps({"passed":False,"stage":"09F"}),encoding="utf-8")
    parent=verify_09e(data_dir,output_dir)
    sources={n:sha256_file(output_dir/n) for n in [BASE,STD,OBS,CONTRASTS,SELECTION,CASE_CONTEXT]}
    raw=data_dir/"player_play.csv"
    raw_hash=sha256_file(raw)
    print("[PASS] 09A–09E publication lineage verified; original figures untouched.")
    primary_raw=prepare_primary(pd.read_csv(output_dir/BASE,low_memory=False))
    primary=prepare_joint(primary_raw)
    for name,count in [("opportunities",len(primary)),("pressures",int(primary.pressure_flag.sum())),
                       ("players",primary.nfl_id.nunique()),("games",primary.game_id.nunique())]:
        if count!=WINDOW_ANCHORS[f"primary_1s_{name}"]:
            raise ValueError(f"Original population differs: {name}")
    cells,contr,diag=estimate(primary,PRIMARY,CORE)
    replay=verify_replay(cells,pd.read_csv(output_dir/STD))
    if contr["interval_status"]!="AVAILABLE":
        raise ValueError("Primary contrast interval unavailable; inspect covariance.")
    # All profile estimates checked before adding any contextual sensitivity.
    print("[PASS] Original nine-cell model independently refit; counts and probabilities reproduced.")
    print("Loading down, yards to go and receiver alignment from player_play.csv...",flush=True)
    joined=prepare_joint(extract_context(raw,primary_raw))
    cols=KEYS+["depth_group","lateral_group","formation_model"]
    if not joined[cols].reset_index(drop=True).equals(primary[cols].reset_index(drop=True)):
        raise ValueError("Metadata enrichment changed original movement groups or opportunity order.")
    joined,coverage=context_groups(joined)
    print(f"[PASS] {len(joined):,}/{len(primary):,} exact player-play metadata matches; no cohort rows dropped.")
    cases=review_cases(pd.read_csv(output_dir/SELECTION),pd.read_csv(output_dir/CASE_CONTEXT),joined)
    print("[PASS] Approved F01 and both same-profile counterexamples replayed.")
    results=[cells]; summaries=[contr]; diagnostics=[diag]
    # Same movement categories and full eligible cohort retained. A single-rusher
    # sensitivity changes the standardization population, reported explicitly.
    for name,pop in [(EXPANDED,joined),(SINGLE,joined.loc[joined.pass_rushers_encountered.eq(1)].copy())]:
        print(f"Fitting: {name} ({len(pop):,} opportunities)",flush=True)
        if pop.empty or len(summarize_joint_profiles(pop))!=9:
            raise ValueError(f"Missing joint profile support: {name}")
        a,b,c=estimate(pop,name,CORE+EXTRA)
        results.append(a);summaries.append(b);diagnostics.append(c)
    summary=pd.DataFrame(summaries)
    prior=pd.read_csv(output_dir/CONTRASTS)
    # Preserve historical estimates verbatim, no invented CIs for old models.
    review = pd.DataFrame([
        {"issue":"Protection scheme", "status":"UNOBSERVED", "interpretation":"No scheme, assignment, coordinated whole-line movement or rusher technique inferred."},
        {"issue":"Timing", "status":"CONDITIONAL", "interpretation":"Valid complete 0–1 s pre-pressure windows only; findings do not describe earlier pressure opportunities."},
        {"issue":"Context", "status":"SUPPLEMENTAL", "interpretation":"Only down, distance and receiver alignment added. Realized dropback duration, pass length and future outcomes are not control variables."},
        {"issue":"Selection", "status":"CONDITIONAL", "interpretation":"66 eligible linemen with NFL exposure; not all prospects. Categories were developed in historical research."},
        {"issue":"Cases", "status":"DESCRIPTIVE", "interpretation":"Approved selected examples and counterexamples are not matched assignments or causal tests."},
        {"issue":"Uncertainty", "status":"MODEL_BASED", "interpretation":CI_NOTE},
    ])
    exports={"F02_robustness_cells.csv":pd.concat(results,ignore_index=True),
             "F02_robustness_contrasts.csv":summary,
             "F02_robustness_replay.csv":replay,
             "F02_context_coverage.csv":coverage,
             "F02_robustness_diagnostics.csv":pd.DataFrame(diagnostics),
             "F02_existing_sensitivity.csv":prior,
             "F02_case_counterexamples.csv":cases,
             "scientific_review_09f.csv":review}
    hashes={n:_write_csv(folder,n,t) for n,t in exports.items()}
    if (sha256_file(raw)!=raw_hash or any(sha256_file(output_dir/n)!=h for n,h in sources.items())
        or verify_09e(data_dir,output_dir)!=parent):
        raise ValueError("Source changed during robustness stage.")
    path.write_text(json.dumps({"stage":"09F","passed":True,"versions":versions(),
        "previous_figure_manifest_sha256":parent,"source_sha256":sources,
        "raw_player_play_sha256":raw_hash,"output_sha256":hashes,
        "interval_method":CI_NOTE,"context_specs":CORE+EXTRA,"distance_bins":["0-3","4-6","7-10","11+"],
        "rare_category_min_count":100,"rare_pool_fallback":"modal level if total pooled count below 100", "tracking_rescan":False,
        "original_figures_modified":False,"sensitivity_not_causal":True},indent=2)+"\n",encoding="utf-8")
    print("\nPRESSURE CONTRAST (high-depth/low-lateral minus low-depth/high-lateral, pp)")
    print(summary[["model","opportunities","low_depth_high_lateral_pct","high_depth_low_lateral_pct",
                   "joint_profile_spread_pp","ci_lower_pp","ci_upper_pp","interval_status"]].round(3).to_string(index=False))
    print(f"\nExports: {folder}\nPASS: Step 09F reconstruction and supplemental analyses. Review results before 09G.")
    return True
