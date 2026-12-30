"""Predefined descriptive candidates; never a scouting score or new inference.

F01: same-player, same actual C/G/T, formation, season and one recorded
rusher; joint outer-quintile labels. F06: same year/pre-draft grouping,
Combine-only trait contrasts; linked movement and effectiveness counterexamples.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from config import (CASE_STUDY_CONFIG as CFG, DEPTH_FEATURE, LATERAL_FEATURE,
                    ALTERNATIVE_LATERAL_FEATURE, PLAYER_PLAY_KEYS, NFL_TRANSLATION_MAPPING)
from src.analysis.nfl_joint import prepare_primary, prepare_joint
from src.data_validation import require_unique_keys

STRATA = ["draft_year", "combine_position_group"]
MPB = "movement_profile_balance_pp"
POE = "pressure_over_expected_pp"
PRIMARY_MAPPINGS = [(c, n, domain) for c, n, priority, domain in NFL_TRANSLATION_MAPPING if priority == "primary"]
TRAITS = CFG["trait_features"]
TRAIT_UNITS = ["yards", "yards/second", "yards/second^2", "yards/second^2"]
# Units of the five locked translation mappings and the two descriptive targets.
LINK_UNITS = {f: unit for (c,n,_),unit in zip(PRIMARY_MAPPINGS,
    ("yards","yards","yards/second","yards","ratio")) for f in (c,n)}
LINK_UNITS.update({MPB:"percentage points",POE:"percentage points"})


def midpoint_rank(values):
    """Average tied ranks mapped to (0,1), not a better/worse score."""
    n = values.notna().sum()
    return (values.rank(method="average") - 0.5) / n if n else values.astype(float)


def _percentile_by_stratum(data, column):
    grouped = data.groupby(STRATA, observed=True)[column]
    ranks = grouped.transform(midpoint_rank)
    sizes = grouped.transform("count").astype(int)
    return ranks.where(sizes.ge(CFG["player_min_reference_group"])), sizes


def _band(ranks):
    return pd.Series(np.select(
        [ranks.le(CFG["player_low_percentile"]), ranks.ge(CFG["player_high_percentile"])],
        ["Low", "High"], default="Middle"), index=ranks.index).where(ranks.notna(), "Unavailable")


def prepare_play_pool(features):
    """Apply original joint classifications on the *full* primary population first."""
    data = prepare_joint(prepare_primary(features)).reset_index(drop=True)
    require_unique_keys(data, PLAYER_PLAY_KEYS, "case play primary population")
    data["joint_profile"] = data["depth_group"] + "/" + data["lateral_group"]
    for feature, name in [(DEPTH_FEATURE, "depth_pctile"), (LATERAL_FEATURE, "lateral_pctile")]:
        data[name] = data.groupby("lined_up_position", observed=True)[feature].transform(midpoint_rank)
    # A representative example lies near the observed cell's median rank,
    # not at a visually dramatic extreme. Calculate centers BEFORE case filters.
    cell = data.groupby(["lined_up_position", "joint_profile"], observed=True)
    data["profile_typicality_distance"] = sum(
        (data[name] - cell[name].transform("median")).abs()
        for name in ("depth_pctile", "lateral_pctile")
    )
    pressure_time_ok = data["pressure_flag"].eq(0) | data["time_to_pressure_allowed"].gt(CFG["play_window_seconds"])
    conditions = [
        ("Primary one-second population", pd.Series(True, index=data.index)),
        ("Exactly one recorded rusher", data["pass_rushers_encountered"].eq(CFG["play_rusher_count"])),
        ("Known formation", ~data["offense_formation"].eq("UNKNOWN")),
        ("Exactly one recorded snap", data["snap_event_count"].eq(1)),
        ("Known timing; clean or pressure after window",
         data["nfl_1s_pressure_timing_unknown"].eq(False) & pressure_time_ok),
    ]
    keep = pd.Series(True, index=data.index)
    attrition = []
    for name, mask in conditions:
        previous = int(keep.sum())
        keep &= mask
        attrition.append(dict(stage=name, opportunities=int(keep.sum()), removed=previous-int(keep.sum()),
                              players=data.loc[keep,"nfl_id"].nunique(),
                              games=data.loc[keep,"game_id"].nunique()))
    return data, data.loc[keep].copy(), pd.DataFrame(attrition)


PLAY_FIELDS = ["game_id", "play_id", "play_direction", "snap_time", "snap_x", "snap_y",
               "dropback_duration", "time_to_pressure_allowed", "pressure_flag",
               "joint_profile", "depth_group", "lateral_group", DEPTH_FEATURE, LATERAL_FEATURE,
               ALTERNATIVE_LATERAL_FEATURE, "nfl_1s_path_distance", "depth_pctile",
               "lateral_pctile", "profile_typicality_distance"]


def _best_play_pair(clean, pressure):
    """Same game preferred; then minimize typicality distance with fixed ID tie-break."""
    sort_cols = ["profile_typicality_distance", "game_id", "play_id"]
    clean = clean.sort_values(sort_cols, kind="stable")
    pressure = pressure.sort_values(sort_cols, kind="stable")
    common = sorted(set(clean["game_id"]) & set(pressure["game_id"]))
    if common:
        pairs = [(clean.loc[clean["game_id"].eq(g)].iloc[0],
                  pressure.loc[pressure["game_id"].eq(g)].iloc[0]) for g in common]
        a, b = min(pairs, key=lambda pair: (
            pair[0]["profile_typicality_distance"]+pair[1]["profile_typicality_distance"],
            int(pair[0]["game_id"]), int(pair[0]["play_id"]), int(pair[1]["play_id"])))
    else:
        a, b = clean.iloc[0], pressure.iloc[0]
    if (a["game_id"], a["play_id"]) == (b["game_id"], b["play_id"]):
        raise ValueError("A matched pair cannot use the same player-play twice.")
    return a, b


def select_play_pairs(pool, player_metadata):
    """At most one pair per player, role and case; retain all matchable counts."""
    meta = player_metadata.set_index("nfl_id")
    rows, coverage = [], []
    match = CFG["play_match_columns"]
    for spec in CFG["play_cases"]:
        case_rows = []
        for keys, subgroup in pool.groupby(match, sort=True, observed=True):
            clean = subgroup.loc[subgroup["joint_profile"].eq(spec["clean_profile"]) & subgroup["pressure_flag"].eq(0)]
            pressure = subgroup.loc[subgroup["joint_profile"].eq(spec["pressure_profile"]) & subgroup["pressure_flag"].eq(1)]
            if clean.empty or pressure.empty:
                continue
            a,b = _best_play_pair(clean,pressure)
            row = dict(zip(match,keys))
            m = meta.loc[row["nfl_id"]]
            row.update(case=spec["case"], display_name=m["display_name"], draft_year=m["draft_year"],
                       pre_draft_position=m["nfl_position"],
                       same_game=bool(a["game_id"]==b["game_id"]),
                       matched_clean_pool=len(clean), matched_pressure_pool=len(pressure),
                       matched_total_opportunities=len(subgroup),
                       pair_typicality_distance=float(a["profile_typicality_distance"]+b["profile_typicality_distance"]))
            for side, play in [("clean",a),("pressure",b)]:
                row.update({f"{side}_{field}":play[field] for field in PLAY_FIELDS})
            case_rows.append(row)
        for position in ["C","G","T"]:
            candidates = [r for r in case_rows if r["lined_up_position"]==position]
            candidates.sort(key=lambda r:(not r["same_game"],r["pair_typicality_distance"],r["nfl_id"],
                                           r["clean_game_id"],r["clean_play_id"],r["pressure_game_id"],r["pressure_play_id"]))
            chosen, used = [], set()
            for row in candidates:
                if row["nfl_id"] not in used:
                    used.add(row["nfl_id"])
                    chosen.append(row)
                if len(chosen)>=CFG["play_max_pairs_per_case_alignment"]:
                    break
            pos_pool = pool.loc[pool["lined_up_position"].eq(position)]
            coverage.append(dict(case=spec["case"],actual_alignment=position,
              clean_pool=int((pos_pool["joint_profile"].eq(spec["clean_profile"])&pos_pool["pressure_flag"].eq(0)).sum()),
              pressure_pool=int((pos_pool["joint_profile"].eq(spec["pressure_profile"])&pos_pool["pressure_flag"].eq(1)).sum()),
              matchable_contexts=len(candidates),matchable_players=len({r["nfl_id"] for r in candidates}),
              same_game_contexts=sum(r["same_game"] for r in candidates),shortlisted_pairs=len(chosen)))
            for rank,row in enumerate(chosen,1):
                row.update(candidate_id=f"PLAY-{spec['case']}-{position}-{rank:02d}",rank=rank)
                rows.append(row)
    fields=["candidate_id","case","rank","display_name","draft_year","pre_draft_position",*match,
            "same_game","matched_clean_pool","matched_pressure_pool","matched_total_opportunities",
            "pair_typicality_distance",*[f"{side}_{f}" for side in ("clean","pressure") for f in PLAY_FIELDS]]
    return pd.DataFrame(rows,columns=fields),pd.DataFrame(coverage)


def prepare_player_profiles(combine, nfl, robust, direct):
    """Join verified tables by ID, keeping E02 inclusive vs E05 strict targets distinct."""
    for table in (combine,nfl,robust,direct):
        require_unique_keys(table,["nfl_id"],"case player profile")
        if set(table["nfl_id"])!=set(combine["nfl_id"]):
            raise ValueError("Case player tables do not share the primary cohort.")
    df = combine.merge(nfl,on="nfl_id",validate="one_to_one")
    df["combine_position_group"] = np.where(df["nfl_position"].eq("T"),"T","IOL")
    df = df.merge(robust.rename(columns={"alignment_group":"nfl_alignment_group"}),on="nfl_id",validate="one_to_one")
    direct_fields=["nfl_id","opportunities","games",MPB,POE]
    df=df.merge(direct[direct_fields].rename(columns={k:"direct_"+k for k in direct_fields if k!="nfl_id"}),
                on="nfl_id",validate="one_to_one")
    if not (df["opportunities"].eq(df["nfl_1s_pre_pressure_opportunities"]).all()
            and df["opportunities"].eq(df["direct_opportunities"]).all()
            and df["games"].eq(df["direct_games"]).all()):
        raise ValueError("Player opportunity/game support differs across verified definitions.")
    df["player_support_ok"] = df["opportunities"].ge(CFG["player_min_opportunities"])&df["games"].ge(CFG["player_min_games"])
    df["drop_usable"] = df["drop_available"].eq(True)&df["drop_n_recordings"].ge(1)
    df["wave_usable"] = (df["wave_available"].eq(True)&df["wave_valid_segmentation"].eq(True)
        &df["wave_lateral_event_count"].ge(2)&df["wave_lateral_low_event_support"].eq(False))
    df["mirror_usable"] = (df["mirror_available"].eq(True)&df["mirror_n_recordings"].ge(1)
        &df["mirror_invalid_segmentation_flag"].eq(False)&df["mirror_low_motion_coverage_flag"].eq(False))
    df["quality_flag_count"] = (df["drop_n_sensitivity_flagged"].fillna(0).gt(0).astype(int)
        +sum(df[c].eq(True).astype(int) for c in ["wave_onset_sensitive_flag","wave_sprint_boundary_sensitive_flag",
             "mirror_onset_sensitive_flag","mirror_terminal_sensitive_flag","mirror_low_event_support_flag",
             "mirror_finish_not_reached_flag","mirror_long_recording_flag"]))
    # Reference ranks use available observed values in the same draft class and
    # pre-draft group, BEFORE candidate eligibility or NFL outcome filtering.
    features = list(dict.fromkeys(TRAITS+[c for c,n,_ in PRIMARY_MAPPINGS]+[n for c,n,_ in PRIMARY_MAPPINGS]+[MPB,POE]))
    for feature in features:
        df[f"{feature}__pctile"],df[f"{feature}__reference_n"]=_percentile_by_stratum(df,feature)
    df["trait_eligible"]=(df["player_support_ok"]&df["drop_usable"]&df["wave_usable"]&df["mirror_usable"]
        &df["drop_onset_1p0s_depth_gain__n_valid"].ge(1)
        &df[[f"{f}__pctile" for f in TRAITS]].notna().all(axis=1))
    return df.sort_values("nfl_id",kind="stable").reset_index(drop=True)


PLAYER_FIELDS=["nfl_id","display_name","nfl_position","nfl_alignment_group","opportunities","games",
               "pressure_rate_pct","expected_pressure_pct",MPB,POE,"direct_"+MPB,"direct_"+POE,
               "quality_flag_count","drop_n_recordings","drop_onset_1p0s_depth_gain__n_valid","drop_n_sensitivity_flagged","wave_lateral_event_count",
               "wave_onset_sensitive_flag","wave_sprint_boundary_sensitive_flag","mirror_n_recordings",
               "mirror_n_reversals","mirror_onset_sensitive_flag","mirror_finish_not_reached_flag",
               "mirror_low_event_support_flag"]


def _pair_meta(a,b):
    return {"draft_year":a["draft_year"],"combine_position_group":a["combine_position_group"],
            "same_dominant_nfl_alignment":bool(a["nfl_alignment_group"]==b["nfl_alignment_group"]),
            **{f"{side}_{field}":p[field] for side,p in [("a",a),("b",b)] for field in PLAYER_FIELDS}}


def _diverse_shortlist(rows,limit,sort_key):
    """Deterministic ranking, one use per player per candidate list."""
    chosen,used=[],set()
    for row in sorted(rows,key=sort_key):
        ids={row["a_nfl_id"],row["b_nfl_id"]}
        if used.isdisjoint(ids):
            chosen.append(row);used.update(ids)
        if len(chosen)>=limit:
            break
    return chosen


def select_trait_pairs(players):
    """Rank using four observed Combine traits ONLY; NFL outcomes displayed, not ranked."""
    results,coverage=[],[]
    for (year,position),all_players in players.groupby(STRATA,sort=True):
        eligible=all_players.loc[all_players["trait_eligible"]]
        choices=[]
        for a,b in combinations([r for _,r in eligible.iterrows()],2):
            gaps=[abs(a[f"{f}__pctile"]-b[f"{f}__pctile"]) for f in TRAITS]
            dimensions=sum(g>=CFG["trait_min_percentile_gap"] for g in gaps)
            if dimensions<CFG["trait_min_contrasting_dimensions"]:
                continue
            row=_pair_meta(a,b)
            row.update(contrasting_dimensions=dimensions,mean_absolute_trait_percentile_gap=float(np.mean(gaps)),
                       total_quality_flags=int(a["quality_flag_count"]+b["quality_flag_count"]))
            for side,p in [("a",a),("b",b)]:
                for f in TRAITS:
                    for key in [f,f"{f}__pctile",f"{f}__reference_n"]:
                        row[f"{side}_{key}"]=p[key]
            choices.append(row)
        shortlisted=_diverse_shortlist(choices,CFG["trait_max_pairs_per_class_position"],
           lambda r:(-r["contrasting_dimensions"],-r["mean_absolute_trait_percentile_gap"],
                     r["total_quality_flags"],r["a_nfl_id"],r["b_nfl_id"]))
        coverage.append(dict(draft_year=year,combine_position_group=position,reference_players=len(all_players),
                             eligible_players=len(eligible),qualifying_pairs=len(choices),shortlisted_pairs=len(shortlisted)))
        for rank,row in enumerate(shortlisted,1):
            row.update(candidate_id=f"TRAIT-{year}-{position}-{rank:02d}",rank=rank)
            results.append(row)
    fields=["candidate_id","rank","draft_year","combine_position_group","same_dominant_nfl_alignment",
            "contrasting_dimensions","mean_absolute_trait_percentile_gap","total_quality_flags",
            *[f"{side}_{f}" for side in ("a","b") for f in PLAYER_FIELDS],
            *[f"{side}_{f}{suffix}" for side in ("a","b") for f in TRAITS for suffix in ("","__pctile","__reference_n")]]
    return pd.DataFrame(results,columns=fields),pd.DataFrame(coverage)


def _linked_pair_candidates(players, x, y, eligible, kind, relationship, domain):
    """Same class/position and same extreme X band, opposite Y bands.
    Rank by comparable X, actual alignment, Y contrast, ID; outcome is never a claim.
    """
    base=players.loc[eligible&players[[f"{x}__pctile",f"{y}__pctile"]].notna().all(axis=1)].copy()
    base["x_band"]=_band(base[f"{x}__pctile"]);base["y_band"]=_band(base[f"{y}__pctile"])
    all_rows=[]; coverage=[]
    limit=CFG["translation_max_pairs_per_relationship_position_band"] if kind=="TRANSLATION" else CFG["effectiveness_max_pairs_per_position_band"]
    for pos in ["IOL","T"]:
        for band in ["Low","High"]:
            group=base.loc[base["combine_position_group"].eq(pos)&base["x_band"].eq(band)]
            candidates=[]
            for year, sub in group.groupby("draft_year",sort=True):
                # A is numerically lower Y, B higher Y, regardless of which
                # is the concordant or favorable outcome.
                lo=sub.loc[sub["y_band"].eq("Low")];hi=sub.loc[sub["y_band"].eq("High")]
                for _,a in lo.iterrows():
                    for _,b in hi.iterrows():
                        row=_pair_meta(a,b)
                        row.update(case=kind.lower(),relationship=relationship,comparison_domain=domain,
                                   x_feature=x,y_feature=y,x_unit=LINK_UNITS.get(x,"unspecified"),y_unit=LINK_UNITS.get(y,"unspecified"),x_band=band,matched_low_y_pool=len(lo),matched_high_y_pool=len(hi),
                                   x_percentile_gap=abs(a[f"{x}__pctile"]-b[f"{x}__pctile"]),
                                   y_percentile_gap=b[f"{y}__pctile"]-a[f"{y}__pctile"],
                                   total_quality_flags=int(a["quality_flag_count"]+b["quality_flag_count"]))
                        for side,p in [("a",a),("b",b)]:
                            for axis,f in [("x",x),("y",y)]:
                                row.update({f"{side}_{axis}_value":p[f],f"{side}_{axis}_pctile":p[f"{f}__pctile"],
                                            f"{side}_{axis}_reference_n":p[f"{f}__reference_n"]})
                            row[f"{side}_nfl_feature_valid_n"]=p.get(f"{y}__n_valid",p["opportunities"])
                        candidates.append(row)
            chosen=_diverse_shortlist(candidates,limit,lambda r:(
                not r["same_dominant_nfl_alignment"],r["x_percentile_gap"],-r["y_percentile_gap"],
                r["total_quality_flags"],r["a_nfl_id"],r["b_nfl_id"]))
            coverage.append(dict(case=kind.lower(),relationship=relationship,x_feature=x,y_feature=y,
                 combine_position_group=pos,x_band=band,eligible_players_in_band=len(group),
                 low_y_players=int(group["y_band"].eq("Low").sum()),high_y_players=int(group["y_band"].eq("High").sum()),
                 qualifying_pairs=len(candidates),shortlisted_pairs=len(chosen)))
            for rank,row in enumerate(chosen,1):
                row.update(candidate_id=f"{kind}-{relationship}-{pos}-{band}-{rank:02d}",rank=rank)
                all_rows.append(row)
    return all_rows,coverage


LINK_FIELDS=["candidate_id","case","rank","relationship","comparison_domain","draft_year","combine_position_group",
             "same_dominant_nfl_alignment","x_feature","y_feature","x_unit","y_unit","x_band","matched_low_y_pool","matched_high_y_pool",
             "x_percentile_gap","y_percentile_gap","total_quality_flags",
             *[f"{side}_{f}" for side in ("a","b") for f in PLAYER_FIELDS],
             *[f"{side}_{axis}_{metric}" for side in ("a","b") for axis in ("x","y") for metric in ("value","pctile","reference_n")],
             "a_nfl_feature_valid_n","b_nfl_feature_valid_n"]


def select_linkage_pairs(players):
    """Five originally primary translation comparisons; E02 MPB/POE illustration separately."""
    rows,coverage=[],[]
    for number,(c,n,domain) in enumerate(PRIMARY_MAPPINGS,1):
        drill=c.split("_")[0]
        eligible=players["player_support_ok"]&players[f"{drill}_usable"]&players[f"{n}__n_valid"].ge(CFG["player_min_nfl_feature_support"])
        if drill=="drop":
            eligible &= players[f"{c}__n_valid"].ge(1)
        r,k=_linked_pair_candidates(players,c,n,eligible,"TRANSLATION",f"{number:02d}",domain)
        rows.extend(r);coverage.extend(k)
    # This is the outcome-informed inclusive E02 definition, NOT the strict E05
    # targets or fold-specific predictive targets. Require available drill support
    # so these players can also be examined in Combine footage/tracking.
    eligible=players["player_support_ok"]&players["mirror_usable"]
    e,k=_linked_pair_candidates(players,MPB,POE,eligible,"EFFECTIVENESS","MPB-POE","Descriptive E02 movement balance and pressure")
    coverage.extend(k)
    return pd.DataFrame(rows,columns=LINK_FIELDS),pd.DataFrame(e,columns=LINK_FIELDS),pd.DataFrame(coverage)


def build_case_tables(features,combine,nfl,robust,direct):
    full,pool,attrition=prepare_play_pool(features)
    plays,play_coverage=select_play_pairs(pool,combine)
    players=prepare_player_profiles(combine,nfl,robust,direct)
    traits,trait_coverage=select_trait_pairs(players)
    translation,effectiveness,link_coverage=select_linkage_pairs(players)
    return {
        "case_play_attrition.csv":attrition,
        "case_play_match_coverage.csv":play_coverage,
        "case_nfl_play_pairs.csv":plays,
        "case_player_profiles.csv":players,
        "case_trait_pair_coverage.csv":trait_coverage,
        "case_combine_trait_pairs.csv":traits,
        "case_translation_pairs.csv":translation,
        "case_effectiveness_counterexample_pairs.csv":effectiveness,
        "case_player_linkage_coverage.csv":link_coverage,
        "case_trait_dictionary.csv":pd.DataFrame({"feature":TRAITS,"unit":TRAIT_UNITS,
            "reference":"Same draft class and pre-draft IOL/T; available observed values",
            "interpretation":"Descriptive magnitude, not a better/worse grade"}),
    }
