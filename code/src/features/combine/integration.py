"""Integrate raw Combine measurements and reproduce descriptive relationships.

Inputs are fresh production player and dictionary tables. No NFL outcomes,
historical comparison files, imputation, or fitted scouting transformations enter
these calculations. Descriptive ranks are not holdout-safe model inputs.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from config import (
    COMBINE_METADATA_COLS, INTEGRATION_DRILL_SOURCES, INTEGRATION_FEATURE_GROUPS,
    INTEGRATION_CONFIG, TARGETED_COMPARISONS, INTEGRATION_MOVEMENT_MAPPING,
    INTEGRATION_DRILL_LIMITATIONS, INTEGRATION_INITIAL_SHORTLIST,
    INTEGRATION_CLASS_REVIEW_THRESHOLD, INTEGRATION_MIN_CLASS_PAIR_PLAYERS,
)
from src.data_validation import require_unique_keys


def integrate_player_tables(profiles, player_tables, dictionaries):
    """Left-join onto the audited cohort; validate identity and dictionary mapping."""
    meta = COMBINE_METADATA_COLS
    base = profiles[meta].sort_values(["draft_year", "nfl_position", "display_name"]).reset_index(drop=True)
    require_unique_keys(base, ["nfl_id"], "Combine integration cohort")
    if base[meta].isna().any().any():
        raise ValueError("Missing Combine integration cohort metadata.")
    if set(player_tables) != set(INTEGRATION_DRILL_SOURCES) or set(dictionaries) != set(INTEGRATION_DRILL_SOURCES):
        raise ValueError("Integration requires exactly Drop, Wave and Mirror tables.")
    integrated = base.copy()
    dictionary_parts, metadata_rows = [], []
    for prefix, source in INTEGRATION_DRILL_SOURCES.items():
        players = player_tables[prefix]
        dictionary = dictionaries[prefix].copy()
        require_unique_keys(players, ["nfl_id"], f"{prefix} player features")
        require_unique_keys(dictionary, ["feature"], f"{prefix} feature dictionary")
        if not set(players["nfl_id"]).issubset(base["nfl_id"]):
            raise ValueError(f"{prefix}: unexpected player outside audited cohort.")
        if not set(meta).issubset(players.columns):
            raise ValueError(f"{prefix}: incomplete player identity metadata.")
        check = base.merge(players[meta], on="nfl_id", validate="one_to_one", suffixes=("_base", "_drill"))
        for col in meta[1:]:
            x, y = check[f"{col}_base"], check[f"{col}_drill"]
            bad = int((~(x.eq(y).fillna(False) | (x.isna() & y.isna()))).sum())
            metadata_rows.append({"drill": prefix, "metadata_column": col,
                                  "players_compared": len(check), "mismatches": bad})
            if bad:
                raise ValueError(f"{prefix}: {bad} player {col} metadata mismatches.")
        payload = players.drop(columns=meta[1:]).copy()
        rename = {col: col if col.startswith(f"{prefix}_") else f"{prefix}_{col}"
                  for col in payload if col != "nfl_id"}
        payload = payload.rename(columns=rename)
        availability = f"{prefix}_available"
        if (not payload.columns.is_unique or availability in payload or
                (set(integrated.columns) & set(payload.columns)) - {"nfl_id"}):
            raise ValueError(f"{prefix}: overlapping integration columns.")
        payload[availability] = True
        integrated = integrated.merge(payload, on="nfl_id", how="left", validate="one_to_one")
        integrated[availability] = integrated[availability].eq(True).fillna(False).astype(bool)
        if int(integrated[availability].sum()) != len(players):
            raise ValueError(f"{prefix}: player membership changed.")
        dictionary["source_drill"] = prefix
        # Original readiness dictionary uses feature names with a drill prefix.
        dictionary["integrated_feature"] = dictionary["feature"].map(
            lambda x: x if x.startswith(f"{prefix}_") else f"{prefix}_{x}")
        # Verify this is the exact exported measure, not a support/quality field.
        for row in dictionary.to_dict("records"):
            explicit = row.get("exported_column", row.get("export_column"))
            if not isinstance(explicit, str) or rename.get(explicit, explicit) != row["integrated_feature"]:
                raise ValueError(f"{prefix}: unresolved or inconsistent feature mapping: {row['feature']}")
            if explicit not in players.columns:
                raise ValueError(f"{prefix}: dictionary column absent: {explicit}")
        expected = INTEGRATION_FEATURE_GROUPS[source["drill"]]
        if set(dictionary["integrated_feature"]) != set(expected):
            raise ValueError(f"{prefix}: selected feature set changed.")
        dictionary_parts.append(dictionary)
    dictionary = pd.concat(dictionary_parts, ignore_index=True, sort=False)
    require_unique_keys(dictionary, ["integrated_feature"], "integrated feature dictionary")
    features = dictionary["integrated_feature"].tolist()
    integrated["n_available_drills"] = integrated[[f"{p}_available" for p in INTEGRATION_DRILL_SOURCES]].sum(axis=1)
    require_unique_keys(integrated, ["nfl_id"], "integrated player profiles")
    if len(integrated) != len(base) or set(integrated["nfl_id"]) != set(base["nfl_id"]):
        raise ValueError("Integrated cohort membership changed.")
    for feature in features:
        if not pd.api.types.is_numeric_dtype(integrated[feature]):
            raise ValueError(f"Non-numeric candidate: {feature}")
        if not np.isfinite(integrated[feature].dropna().to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite candidate: {feature}")
    return integrated, dictionary, pd.DataFrame(metadata_rows)


def centered_percentile_rank(series):
    """Original class-centered average ranks; missing observations stay missing."""
    n = series.notna().sum()
    if n < 2:
        return pd.Series(np.nan, index=series.index)
    return (series.rank(method="average") - 0.5) / n - 0.5


def feature_relationships(integrated, dictionary):
    """Original pooled Spearman and Pearson on centered within-class ranks."""
    features = dictionary["integrated_feature"].tolist()
    metadata = dictionary.set_index("integrated_feature")
    ranks = integrated.groupby("draft_year")[features].transform(centered_percentile_rank)
    raw = integrated[features]
    if not ranks.isna().equals(raw.isna()):
        raise ValueError("Class ranks changed missingness; insufficient class support.")
    min_players = INTEGRATION_CONFIG["minimum_pairwise_players"]
    pooled = raw.corr(method="spearman", min_periods=min_players)
    adjusted = ranks.corr(method="pearson", min_periods=min_players)
    valid = raw.notna().astype(int)
    support = valid.T @ valid
    rows = []
    for a, b in combinations(features, 2):
        ma, mb = metadata.loc[a], metadata.loc[b]
        x, y = pooled.loc[a, b], adjusted.loc[a, b]
        rows.append({
            "feature_a": a, "feature_b": b,
            "drill_a": INTEGRATION_DRILL_SOURCES[ma["source_drill"]]["drill"],
            "drill_b": INTEGRATION_DRILL_SOURCES[mb["source_drill"]]["drill"],
            "domain_a": ma["movement_domain"], "domain_b": mb["movement_domain"],
            "priority_a": ma["priority"], "priority_b": mb["priority"],
            "relationship_type": "within_drill" if ma["source_drill"] == mb["source_drill"] else "cross_drill",
            "valid_players": support.loc[a, b], "pooled_spearman": x,
            "within_year_rank_correlation": y, "absolute_pooled_correlation": abs(x),
            "absolute_within_year_correlation": abs(y), "class_adjustment_difference": abs(x-y),
        })
    pairs = pd.DataFrame(rows)
    pairs["strong_relationship"] = pairs["absolute_within_year_correlation"] >= INTEGRATION_CONFIG["strong_correlation_threshold"]
    pairs["potential_redundancy"] = pairs["absolute_within_year_correlation"] >= INTEGRATION_CONFIG["redundancy_threshold"]
    pairs["class_sensitive"] = pairs["class_adjustment_difference"] >= INTEGRATION_CONFIG["class_sensitivity_threshold"]
    cross = pairs.loc[pairs["relationship_type"].eq("cross_drill")]
    summary = cross.groupby(["drill_a", "drill_b"]).agg(
        feature_pairs=("feature_a", "size"),
        median_absolute_pooled=("absolute_pooled_correlation", "median"),
        median_absolute_within_year=("absolute_within_year_correlation", "median"),
        maximum_absolute_within_year=("absolute_within_year_correlation", "max"),
        strong_relationships=("strong_relationship", "sum"),
        potentially_redundant_pairs=("potential_redundancy", "sum"),
        class_sensitive_pairs=("class_sensitive", "sum"),
    ).reset_index()
    # Extra dynamic support is kept separate from the original pair schema.
    summary = summary.merge(
        cross.groupby(["drill_a", "drill_b"]).agg(
            estimated_pairs=("within_year_rank_correlation", "count"),
            minimum_pairwise_players=("valid_players", "min"),
        ).reset_index(), on=["drill_a", "drill_b"], validate="one_to_one")
    targeted = []
    for domain, a, b in TARGETED_COMPARISONS:
        row = {"comparison": domain, "feature_a": a, "feature_b": b,
               "valid_players": support.loc[a, b], "pooled_spearman": pooled.loc[a, b],
               "within_year_rank_correlation": adjusted.loc[a, b]}
        for year, group in integrated.groupby("draft_year"):
            paired = group[[a, b]].dropna()
            row[f"players_{year}"] = len(paired)
            row[f"spearman_{year}"] = (paired[a].corr(paired[b], method="spearman")
                                        if len(paired) >= INTEGRATION_MIN_CLASS_PAIR_PLAYERS else np.nan)
        targeted.append(row)
    return pairs, pd.DataFrame(targeted), summary


def build_readiness_dictionary(integrated, dictionary):
    """Retain original sensitivity information and conceptual NFL mapping."""
    mapping = pd.DataFrame([
        {"integrated_feature": feature, "integrated_movement_domain": domain,
         "proposed_nfl_measurement": config["nfl_candidate"],
         "provisional_nfl_feasibility": config["feasibility"]}
        for domain, config in INTEGRATION_MOVEMENT_MAPPING.items() for feature in config["features"]
    ])
    require_unique_keys(mapping, ["integrated_feature"], "conceptual NFL mapping")
    if set(mapping["integrated_feature"]) != set(dictionary["integrated_feature"]):
        raise ValueError("NFL mapping does not cover the selected Combine features.")
    rows = []
    for feature in dictionary["integrated_feature"]:
        values = integrated[feature]
        valid = integrated[["draft_year", feature]].dropna()
        grand = valid[feature].mean()
        total_ss = ((valid[feature] - grand)**2).sum()
        between_ss = sum(len(g) * (g[feature].mean()-grand)**2 for _, g in valid.groupby("draft_year"))
        rows.append({
            "integrated_feature": feature,
            "integrated_valid_players": int(values.notna().sum()),
            "integrated_missing_players": int(values.isna().sum()),
            "integrated_coverage_pct": values.notna().mean()*100,
            "integrated_year_eta_squared": between_ss / total_ss if total_ss > 0 else np.nan,
            "integrated_median": values.median(),
            "integrated_iqr": values.quantile(.75)-values.quantile(.25),
        })
    readiness = pd.DataFrame(rows)
    readiness["class_effect_review_flag"] = readiness["integrated_year_eta_squared"] >= INTEGRATION_CLASS_REVIEW_THRESHOLD
    mapping["initial_nfl_exploration"] = mapping["integrated_feature"].isin(INTEGRATION_INITIAL_SHORTLIST)
    dictionary = dictionary.copy()
    dictionary["drill_protocol_limitation"] = dictionary["source_drill"].map(INTEGRATION_DRILL_LIMITATIONS)
    dictionary = dictionary.merge(readiness, on="integrated_feature", validate="one_to_one").merge(
        mapping, on="integrated_feature", validate="one_to_one")
    dictionary["source_drill"] = dictionary["source_drill"].map(
        {key: cfg["drill"] for key, cfg in INTEGRATION_DRILL_SOURCES.items()})
    return dictionary


def build_integrated_tables(profiles, player_tables, dictionaries):
    """Produce the fourteen original exports plus explicit support/identity summaries."""
    integrated, source_dict, metadata_checks = integrate_player_tables(profiles, player_tables, dictionaries)
    pairs, targeted, relationship_summary = feature_relationships(integrated, source_dict)
    dictionary = build_readiness_dictionary(integrated, source_dict)
    features = dictionary["integrated_feature"].tolist()
    raw_profiles = integrated.sort_values(["draft_year", "nfl_position", "nfl_id"]).reset_index(drop=True)
    raw = raw_profiles[COMBINE_METADATA_COLS + features].copy()
    percentile = raw[COMBINE_METADATA_COLS].copy()
    percentile[features] = raw.groupby("draft_year")[features].rank(method="average", pct=True)*100
    if not percentile[features].isna().equals(raw[features].isna()):
        raise ValueError("Descriptive class percentiles changed missingness.")
    shortlist = dictionary.loc[dictionary["initial_nfl_exploration"]].reset_index(drop=True)
    short_features = shortlist["integrated_feature"].tolist()
    short_profiles = raw[COMBINE_METADATA_COLS + short_features]
    if not np.array_equal(raw[features].notna().sum().to_numpy(), dictionary["integrated_valid_players"].to_numpy()):
        raise ValueError("Feature coverage differs from readiness dictionary.")
    if set(short_features) != set(INTEGRATION_INITIAL_SHORTLIST):
        raise ValueError("Original provisional NFL shortlist changed.")
    coverage = dictionary.groupby("source_drill").agg(
        features=("integrated_feature", "count"), minimum_valid_players=("integrated_valid_players", "min"),
        minimum_coverage_pct=("integrated_coverage_pct", "min"), mean_coverage_pct=("integrated_coverage_pct", "mean"),
        class_review_flags=("class_effect_review_flag", "sum"), initial_shortlist=("initial_nfl_exploration", "sum"),
    ).reset_index()
    cohort = raw.groupby(["draft_year", "nfl_position"]).size().rename("players").reset_index()
    position_medians = raw.groupby("nfl_position")[features].median().T.reset_index().rename(columns={"index": "integrated_feature"})
    position_percentiles = percentile.groupby("nfl_position")[features].median().T.reset_index().rename(columns={"index": "integrated_feature"})
    position_support = raw.groupby("nfl_position")[features].count().T.reset_index().rename(columns={"index": "integrated_feature"})
    class_review = dictionary.loc[dictionary["class_effect_review_flag"]].sort_values(
        "integrated_year_eta_squared", ascending=False).reset_index(drop=True)
    cross = pairs.loc[pairs["relationship_type"].eq("cross_drill")]
    counts = {
        "players": len(raw), "profile_columns": raw_profiles.shape[1], "features": len(features),
        "dictionary_rows": len(dictionary), "all_three_drills": int(raw_profiles["n_available_drills"].eq(3).sum()),
        "complete_all_features": int(raw[features].notna().all(axis=1).sum()),
        "complete_shortlist": int(short_profiles[short_features].notna().all(axis=1).sum()),
        "shortlist_features": len(short_features), "class_review_features": len(class_review),
        "feature_pairs": len(pairs), "cross_drill_pairs": len(cross), "within_drill_pairs": len(pairs)-len(cross),
        "cross_drill_pairs_with_estimates": int(cross["within_year_rank_correlation"].notna().sum()),
        "cross_drill_strong_pairs": int(cross["strong_relationship"].sum()),
        "cross_drill_redundant_pairs": int(cross["potential_redundancy"].sum()),
        "cross_drill_class_sensitive_pairs": int(cross["class_sensitive"].sum()), "targeted_pairs": len(targeted),
    }
    for p, cfg in INTEGRATION_DRILL_SOURCES.items():
        counts[f"{p}_features"] = int(dictionary["source_drill"].eq(cfg["drill"]).sum())
        counts[f"{p}_class_review"] = int(class_review["source_drill"].eq(cfg["drill"]).sum())
    # The original source-validation export was the pre-finalization dictionary
    # (short drill keys rather than full display names). Preserve that schema.
    source_validation = dictionary.copy()
    source_validation["source_drill"] = source_validation["source_drill"].map(
        {cfg["drill"]: key for key, cfg in INTEGRATION_DRILL_SOURCES.items()})
    tables = {
        "combine_integrated_player_profiles.csv": raw_profiles,
        "combine_movement_features.csv": raw,
        "combine_movement_year_percentiles.csv": percentile,
        "combine_movement_feature_dictionary.csv": dictionary,
        "combine_nfl_exploration_shortlist.csv": shortlist,
        "combine_nfl_shortlist_player_profiles.csv": short_profiles,
        "combine_movement_coverage_summary.csv": coverage,
        "combine_movement_cohort_summary.csv": cohort,
        "combine_movement_position_medians.csv": position_medians,
        "combine_movement_position_percentiles.csv": position_percentiles,
        "combine_movement_class_review.csv": class_review,
        "combine_feature_relationships.csv": pairs,
        "combine_targeted_relationships.csv": targeted,
        "combine_source_validation.csv": source_validation,
        "combine_cross_drill_summary.csv": relationship_summary,
        "combine_metadata_checks.csv": metadata_checks,
        "combine_movement_position_support.csv": position_support,
    }
    return tables, counts
