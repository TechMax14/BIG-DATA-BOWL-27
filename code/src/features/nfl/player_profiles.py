"""Player-season/alignment movements and game-split repeatability.
Source: original NFL movement Notebook 06, Cells 8 and 9.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import (
    NFL_REVERSAL_CONFIG, NFL_RELIABILITY_CONFIG, NFL_BASE_CANDIDATES,
    NFL_REVERSAL_CANDIDATES, NFL_PROFILE_FEATURE_DEFINITIONS, NFL_TRANSLATION_MAPPING,
    NFL_PROFILE_MIN_BASE, NFL_PROFILE_MIN_REVERSAL,
)
from src.data_validation import require_unique_keys

def safe_spearman(a, b, minimum_players=10):

    paired = pd.concat(
        [a.rename("a"), b.rename("b")],
        axis=1,
    ).dropna()

    if (
        len(paired) < minimum_players
        or paired["a"].nunique() < 2
        or paired["b"].nunique() < 2
    ):
        return np.nan

    return spearmanr(
        paired["a"],
        paired["b"],
    ).statistic


def evaluate_split_half(
    data,
    feature,
    minimum_observations,
    feature_family,
    position_group="All",
):

    profiles = (
        data.groupby(["nfl_id", "game_half"])[feature]
        .agg(["median", "count"])
        .reset_index()
    )

    medians = (
        profiles.pivot(
            index="nfl_id",
            columns="game_half",
            values="median",
        )
        .reindex(columns=["A", "B"])
    )

    counts = (
        profiles.pivot(
            index="nfl_id",
            columns="game_half",
            values="count",
        )
        .reindex(columns=["A", "B"])
        .fillna(0)
    )

    eligible = (
        counts["A"].ge(minimum_observations)
        & counts["B"].ge(minimum_observations)
    )

    paired = medians.loc[eligible].dropna()

    rho = safe_spearman(
        paired["A"],
        paired["B"],
        NFL_RELIABILITY_CONFIG[
            "minimum_players_for_correlation"
        ],
    )

    return {
        "feature": feature,
        "feature_family": feature_family,
        "position_group": position_group,
        "players_available": len(medians),
        "eligible_players": len(paired),
        "minimum_observations_per_half":
            minimum_observations,
        "split_half_spearman": rho,
        "median_absolute_difference": (
            paired["A"] - paired["B"]
        ).abs().median(),
        "median_half_a": paired["A"].median(),
        "median_half_b": paired["B"].median(),
    }


def calculate_movement_reliability(features, events, primary):
    """Original deterministic alternating games within player-season; actual alignment."""
    game_keys = ["nfl_id", "season", "game_id"]
    splits = features[game_keys].drop_duplicates().sort_values(game_keys).reset_index(drop=True)
    splits["game_half"] = splits.groupby(["nfl_id", "season"]).cumcount().mod(2).map({0:"A",1:"B"})
    base = features.merge(splits, on=game_keys, how="left", validate="many_to_one")
    pre = primary.loc[primary["pre_pressure_window"].eq(True)].merge(
        splits, on=game_keys, how="left", validate="many_to_one")
    for data in (base, pre):
        if data["game_half"].isna().any():
            raise ValueError("Unassigned movement reliability game half.")
        data["position_group"] = data["lined_up_position"].map({"C":"IOL","G":"IOL","T":"T"})
    rows = []
    for feature in NFL_BASE_CANDIDATES:
        window = "1s" if feature.startswith("nfl_1s") else "2s"
        valid = base.loc[base[f"nfl_{window}_pre_pressure_valid"].eq(True)]
        for position in ("All","IOL","T"):
            subset = valid if position=="All" else valid.loc[valid["position_group"].eq(position)]
            rows.append(evaluate_split_half(subset, feature, NFL_RELIABILITY_CONFIG["minimum_base_opportunities_per_half"],
                                           "Base movement", position))
    for feature in NFL_REVERSAL_CANDIDATES:
        for position in ("All","IOL","T"):
            subset = pre if position=="All" else pre.loc[pre["position_group"].eq(position)]
            rows.append(evaluate_split_half(subset, feature, NFL_RELIABILITY_CONFIG["minimum_reversal_events_per_half"],
                                           "Lateral reversal", position))
    threshold_events = events.loc[events["pre_pressure_window"].eq(True)]
    threshold_profiles = threshold_events.groupby(["velocity_threshold","nfl_id"])[NFL_REVERSAL_CANDIDATES].median()
    thresholds = threshold_events.groupby(["velocity_threshold","nfl_id"]).size().unstack("velocity_threshold").fillna(0)
    primary_threshold = NFL_REVERSAL_CONFIG["primary_threshold"]
    min_events = NFL_RELIABILITY_CONFIG["minimum_threshold_events"]
    sensitivity = []
    for feature in NFL_REVERSAL_CANDIDATES:
        profiles = threshold_profiles[feature].unstack("velocity_threshold")
        for alt in NFL_REVERSAL_CONFIG["velocity_thresholds"]:
            if alt == primary_threshold:
                continue
            # Preserve undefined estimates for absent alternative-event support.
            eligible = thresholds.reindex(columns=[primary_threshold,alt], fill_value=0).ge(min_events).all(axis=1)
            paired = profiles.reindex(columns=[primary_threshold,alt]).loc[eligible].dropna()
            sensitivity.append({"feature":feature, "primary_threshold":primary_threshold, "alternative_threshold":alt,
                                "eligible_players":len(paired),
                                "spearman":safe_spearman(paired[primary_threshold],paired[alt]),
                                "median_absolute_difference":(paired[primary_threshold]-paired[alt]).abs().median()})
    return pd.DataFrame(rows), pd.DataFrame(sensitivity), splits


def build_nfl_feature_dictionary(reliability, sensitivity):
    dictionary = pd.DataFrame(NFL_PROFILE_FEATURE_DEFINITIONS, columns=[
        "feature","movement_domain","priority","unit","observation_window"])
    dictionary["profile_feature"] = dictionary.apply(
        lambda r: f"nfl_reversal_{r['feature']}" if r["observation_window"]=="reversal" else r["feature"], axis=1)
    wide = reliability.pivot(index="feature",columns="position_group",values="split_half_spearman").rename(
        columns={"All":"reliability_all","IOL":"reliability_iol","T":"reliability_t"}).reset_index()
    support = reliability.pivot(index="feature",columns="position_group",values="eligible_players").rename(
        columns={"All":"reliability_players_all","IOL":"reliability_players_iol","T":"reliability_players_t"}).reset_index()
    threshold = sensitivity.groupby("feature",as_index=False).agg(
        minimum_threshold_spearman=("spearman","min"),minimum_threshold_players=("eligible_players","min"))
    return dictionary.merge(wide,on="feature",how="left",validate="one_to_one").merge(
        support,on="feature",how="left",validate="one_to_one").merge(
        threshold,on="feature",how="left",validate="one_to_one")


def build_nfl_movement_profiles(base, pre_pressure_events, dictionary, group_keys):
    """Apply original median aggregation. Support is zero when absent; measurements stay missing."""
    profiles = base.groupby(group_keys).size().rename("nfl_total_opportunities").to_frame()
    for window in ["1s","2s"]:
        valid = base.loc[base[f"nfl_{window}_pre_pressure_valid"].eq(True)]
        profiles = profiles.join(valid.groupby(group_keys).size().rename(f"nfl_{window}_pre_pressure_opportunities"))
    for row in dictionary.loc[dictionary["observation_window"].ne("reversal")].itertuples(index=False):
        valid = base.loc[base[f"nfl_{row.observation_window}_pre_pressure_valid"].eq(True)]
        profiles = profiles.join(valid.groupby(group_keys)[row.feature].agg(["median","count"]).rename(
            columns={"median":row.profile_feature,"count":f"{row.profile_feature}__n_valid"}))
    profiles = profiles.join(pre_pressure_events.groupby(group_keys).size().rename("nfl_pre_pressure_reversal_events"))
    for row in dictionary.loc[dictionary["observation_window"].eq("reversal")].itertuples(index=False):
        profiles = profiles.join(pre_pressure_events.groupby(group_keys)[row.feature].agg(["median","count"]).rename(
            columns={"median":row.profile_feature,"count":f"{row.profile_feature}__n_valid"}))
    counts = [c for c in profiles if c.endswith(("__n_valid","_opportunities","_events"))]
    profiles[counts] = profiles[counts].fillna(0).astype(int)
    profiles["nfl_reversal_opportunity_rate"] = profiles["nfl_pre_pressure_reversal_events"] / profiles[
        "nfl_2s_pre_pressure_opportunities"].replace(0,np.nan)
    profiles["nfl_base_support_flag"] = profiles["nfl_1s_pre_pressure_opportunities"].ge(NFL_PROFILE_MIN_BASE) & profiles[
        "nfl_2s_pre_pressure_opportunities"].ge(NFL_PROFILE_MIN_BASE)
    profiles["nfl_reversal_support_flag"] = profiles["nfl_pre_pressure_reversal_events"].ge(NFL_PROFILE_MIN_REVERSAL)
    profiles = profiles.reset_index()
    require_unique_keys(profiles, group_keys, "NFL player movement profiles")
    if profiles["nfl_total_opportunities"].sum()!=len(base) or profiles["nfl_pre_pressure_reversal_events"].sum()!=len(pre_pressure_events):
        raise ValueError("NFL profiles changed opportunity or event membership.")
    # This historical event/opportunity ratio was in [0,1] in the audited cohort;
    # if more than one event per opportunity becomes possible, review interpretation.
    if not profiles["nfl_reversal_opportunity_rate"].dropna().between(0,1).all():
        raise ValueError("Reversal event/opportunity rate exceeds original definition; inspect event counts.")
    return profiles


PROFILE_GROUPS = {
    "nfl_movement_player_profiles.csv":["nfl_id"],
    "nfl_movement_player_season_profiles.csv":["nfl_id","season"],
    "nfl_movement_player_alignment_profiles.csv":["nfl_id","lined_up_position"],
    "nfl_movement_player_season_alignment_profiles.csv":["nfl_id","season","lined_up_position"],
}


def build_profile_tables(base, pre_pressure_events, dictionary):
    tables = {name:build_nfl_movement_profiles(base,pre_pressure_events,dictionary,keys)
              for name,keys in PROFILE_GROUPS.items()}
    player = tables["nfl_movement_player_profiles.csv"]
    rows = []
    for row in dictionary.itertuples(index=False):
        minimum = NFL_PROFILE_MIN_REVERSAL if row.observation_window=="reversal" else NFL_PROFILE_MIN_BASE
        valid = player[row.profile_feature].notna()
        supported = valid & player[f"{row.profile_feature}__n_valid"].ge(minimum)
        rows.append({"feature":row.profile_feature,"priority":row.priority,"valid_players":int(valid.sum()),
                     "supported_players":int(supported.sum()),"minimum_observations":minimum,"coverage_pct":100*valid.mean()})
    tables["nfl_movement_final_feature_coverage.csv"] = pd.DataFrame(rows)
    tables["combine_nfl_movement_mapping.csv"] = pd.DataFrame(NFL_TRANSLATION_MAPPING,columns=[
        "combine_feature","nfl_feature","analysis_priority","comparison_domain"])
    return tables
