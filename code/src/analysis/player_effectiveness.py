"""Descriptive MPB/POE and game-level robustness checks. Source: 08_nfl_movement_effectiveness.ipynb, Cell 7."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

from config import (
    DEPTH_FEATURE, LATERAL_FEATURE, EFFECTIVENESS_SEED, EFFECTIVENESS_BOOTSTRAPS,
    EFFECTIVENESS_GAME_SPLITS, MIN_OPPORTUNITIES, MIN_SPLIT_OPPORTUNITIES,
    MIN_SPLIT_GAMES, MIN_SITUATIONAL_OPPORTUNITIES, THRESHOLD_DEFINITIONS, PLAYER_PLAY_KEYS,
)
from src.modeling.context_pressure import (
    crossfit_expected_pressure, fit_context_model, predict_expected_pressure,
)

MPB = "movement_profile_balance_pp"
POE = "pressure_over_expected_pp"
OUTCOME = "pressure_flag"
POPULATIONS = ["All", "IOL", "T"]


def safe_rho(x, y):
    paired = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(paired) < 5 or paired["x"].nunique() < 2 or paired["y"].nunique() < 2:
        return np.nan
    return float(spearmanr(paired["x"], paired["y"]).statistic)


def fit_movement_thresholds(data, lower, upper):
    thresholds = (data.groupby("lined_up_position")[[DEPTH_FEATURE, LATERAL_FEATURE]]
                  .quantile([lower, upper]).unstack())
    thresholds.columns = ["depth_lower", "depth_upper", "lateral_lower", "lateral_upper"]
    return thresholds


def assign_movement_profiles(data, thresholds):
    """Cell 7 inclusive boundaries; distinct from Cell 5 outer quintiles."""
    result = data.copy().join(thresholds, on="lined_up_position")
    favorable = result[DEPTH_FEATURE].le(result["depth_lower"]) & result[LATERAL_FEATURE].ge(result["lateral_upper"])
    unfavorable = result[DEPTH_FEATURE].ge(result["depth_upper"]) & result[LATERAL_FEATURE].le(result["lateral_lower"])
    result["favorable"] = favorable.astype(int)
    result["unfavorable"] = unfavorable.astype(int)
    result["movement_profile"] = np.select([favorable, unfavorable], ["Favorable", "Unfavorable"], default="Other")
    return result


def build_player_profiles(data, minimum_opportunities=MIN_OPPORTUNITIES, minimum_games=1):
    profiles = (data.groupby("nfl_id")
                .agg(opportunities=(OUTCOME, "size"), games=("game_id", "nunique"),
                     favorable_rate_pct=("favorable", "mean"), unfavorable_rate_pct=("unfavorable", "mean"),
                     pressure_rate_pct=(OUTCOME, "mean"), expected_pressure_pct=("expected_pressure", "mean"))
                .reset_index())
    pct = ["favorable_rate_pct", "unfavorable_rate_pct", "pressure_rate_pct", "expected_pressure_pct"]
    profiles[pct] *= 100
    profiles[MPB] = profiles["favorable_rate_pct"] - profiles["unfavorable_rate_pct"]
    profiles[POE] = profiles["pressure_rate_pct"] - profiles["expected_pressure_pct"]
    return profiles.loc[profiles["opportunities"].ge(minimum_opportunities) & profiles["games"].ge(minimum_games)].copy()


def dominant_alignment(data):
    """Actual NFL dominant alignment; never a pre-draft scouting feature."""
    counts = (data.groupby(["nfl_id", "alignment_group"]).size().rename("opportunities").reset_index()
              .sort_values(["nfl_id", "opportunities", "alignment_group"], ascending=[True, False, True]))
    return counts.drop_duplicates("nfl_id").set_index("nfl_id")["alignment_group"]


def add_alignment(profiles, alignment):
    result = profiles.copy()
    result["alignment_group"] = result["nfl_id"].map(alignment)
    return result


def population_subset(profiles, population):
    return profiles.copy() if population == "All" else profiles.loc[profiles["alignment_group"].eq(population)].copy()


def bootstrap_intervals(profiles):
    # Preserve seed, iteration count and population/feature loop order.
    rng = np.random.default_rng(EFFECTIVENESS_SEED)
    rows = []
    for population in POPULATIONS:
        sample = population_subset(profiles, population)
        for feature in ["favorable_rate_pct", "unfavorable_rate_pct", MPB]:
            x, y = sample[feature].to_numpy(), sample[POE].to_numpy()
            estimates = []
            for _ in range(EFFECTIVENESS_BOOTSTRAPS):
                idx = rng.integers(0, len(sample), len(sample))
                estimate = safe_rho(x[idx], y[idx])
                if np.isfinite(estimate):
                    estimates.append(estimate)
            lo, hi = np.quantile(estimates, [0.025, 0.975])
            rows.append({"population": population, "feature": feature, "players": len(sample),
                         "spearman_rho": safe_rho(x, y), "ci_lower": lo, "ci_upper": hi,
                         "ci_excludes_zero": lo > 0 or hi < 0, "valid_bootstraps": len(estimates)})
    return pd.DataFrame(rows)


def leave_one_out(profiles):
    rows = []
    for population in POPULATIONS:
        sample = population_subset(profiles, population)
        baseline = safe_rho(sample[MPB], sample[POE])
        for nfl_id in sample["nfl_id"]:
            remaining = sample.loc[sample["nfl_id"].ne(nfl_id)]
            rho = safe_rho(remaining[MPB], remaining[POE])
            rows.append({"population": population, "excluded_nfl_id": nfl_id, "players": len(remaining),
                         "baseline_rho": baseline, "leave_one_out_rho": rho, "rho_change": rho - baseline,
                         "absolute_rho_change": abs(rho - baseline)})
    table = pd.DataFrame(rows)
    summary = (table.groupby("population").agg(baseline_rho=("baseline_rho", "first"),
               minimum_rho=("leave_one_out_rho", "min"), maximum_rho=("leave_one_out_rho", "max"),
               maximum_absolute_change=("absolute_rho_change", "max")).reset_index())
    return table, summary


def threshold_sensitivity(data, alignment):
    rows, rates = [], []
    for definition, (lower, upper) in THRESHOLD_DEFINITIONS.items():
        classified = assign_movement_profiles(data, fit_movement_thresholds(data, lower, upper))
        profiles = add_alignment(build_player_profiles(classified), alignment)
        for population in POPULATIONS:
            sample = population_subset(profiles, population)
            rows.append({"definition": definition, "lower_quantile": lower, "upper_quantile": upper,
                         "population": population, "players": len(sample),
                         "mpb_pressure_rho": safe_rho(sample[MPB], sample[POE]),
                         "mean_favorable_pct": sample["favorable_rate_pct"].mean(),
                         "mean_unfavorable_pct": sample["unfavorable_rate_pct"].mean()})
        rate = (classified.groupby("movement_profile").agg(opportunities=(OUTCOME, "size"),
                 pressures=(OUTCOME, "sum"), pressure_rate_pct=(OUTCOME, "mean")).reset_index())
        rate["pressure_rate_pct"] *= 100
        rate["definition"] = definition
        rates.append(rate)
    return pd.DataFrame(rows), pd.concat(rates, ignore_index=True)


def situational_sensitivity(data, profiles, alignment):
    shotgun = data["offense_formation"].eq("SHOTGUN")
    single = data["pass_rushers_encountered"].eq(1)
    rows = []
    for situation, subset in {
        "All opportunities": data, "Shotgun": data.loc[shotgun],
        "Single rusher": data.loc[single], "Shotgun single rusher": data.loc[shotgun & single],
    }.items():
        sub_profiles = add_alignment(build_player_profiles(subset, MIN_SITUATIONAL_OPPORTUNITIES), alignment)
        for population in POPULATIONS:
            sample = population_subset(sub_profiles, population)
            matched = profiles.loc[profiles["nfl_id"].isin(sample["nfl_id"])]
            rows.append({"situation": situation, "population": population, "players": len(sample),
                         "opportunities": sample["opportunities"].sum(),
                         "mpb_pressure_rho": safe_rho(sample[MPB], sample[POE]),
                         "matched_all_rho": safe_rho(matched[MPB], matched[POE])})
    result = pd.DataFrame(rows)
    result["rho_change"] = result["mpb_pressure_rho"] - result["matched_all_rho"]
    return result


def repeated_game_splits(data, alignment):
    splitter = GroupShuffleSplit(n_splits=EFFECTIVENESS_GAME_SPLITS, test_size=0.50,
                                 random_state=EFFECTIVENESS_SEED)
    rows = []
    lower, upper = THRESHOLD_DEFINITIONS["Primary"]
    for split_id, (idx_a, idx_b) in enumerate(splitter.split(data, groups=data["game_id"]), 1):
        print(f"Validating game split {split_id}/{EFFECTIVENESS_GAME_SPLITS}", flush=True)
        a, b = data.iloc[idx_a].copy(), data.iloc[idx_b].copy()
        if not set(a["game_id"]).isdisjoint(b["game_id"]):
            raise ValueError("Game leakage in repeated split.")
        ta, tb = fit_movement_thresholds(a, lower, upper), fit_movement_thresholds(b, lower, upper)
        ma, mb = fit_context_model(a), fit_context_model(b)
        ea, eb = assign_movement_profiles(a, tb), assign_movement_profiles(b, ta)
        ea["expected_pressure"] = predict_expected_pressure(mb, a)
        eb["expected_pressure"] = predict_expected_pressure(ma, b)
        pa = build_player_profiles(ea, MIN_SPLIT_OPPORTUNITIES, MIN_SPLIT_GAMES)
        pb = build_player_profiles(eb, MIN_SPLIT_OPPORTUNITIES, MIN_SPLIT_GAMES)
        paired = add_alignment(pa.merge(pb, on="nfl_id", suffixes=("_A", "_B"), validate="one_to_one"), alignment)
        for population in POPULATIONS:
            sample = population_subset(paired, population)
            ab = safe_rho(sample[f"{MPB}_A"], sample[f"{POE}_B"])
            ba = safe_rho(sample[f"{MPB}_B"], sample[f"{POE}_A"])
            rows.append({"split_id": split_id, "population": population, "players": len(sample),
                         "games_A": a["game_id"].nunique(), "games_B": b["game_id"].nunique(),
                         "mpb_repeatability": safe_rho(sample[f"{MPB}_A"], sample[f"{MPB}_B"]),
                         "pressure_repeatability": safe_rho(sample[f"{POE}_A"], sample[f"{POE}_B"]),
                         "movement_A_pressure_B_rho": ab, "movement_B_pressure_A_rho": ba,
                         "mean_cross_half_rho": (ab + ba) / 2, "both_directions_negative": ab < 0 and ba < 0})
    table = pd.DataFrame(rows)
    summary = (table.groupby("population").agg(
        splits=("split_id", "nunique"), median_players=("players", "median"), minimum_players=("players", "min"),
        median_mpb_repeatability=("mpb_repeatability", "median"), minimum_mpb_repeatability=("mpb_repeatability", "min"),
        median_cross_half_rho=("mean_cross_half_rho", "median"), minimum_cross_half_rho=("mean_cross_half_rho", "min"),
        maximum_cross_half_rho=("mean_cross_half_rho", "max"), negative_direction_fraction=("both_directions_negative", "mean")
    ).reset_index())
    summary["negative_direction_pct"] = summary.pop("negative_direction_fraction") * 100
    return table, summary


def run_player_effectiveness(primary):
    """Final Cell 7 definitions, not preliminary Cell 6 metrics."""
    data = primary.copy().dropna(subset=[DEPTH_FEATURE, LATERAL_FEATURE, OUTCOME]).reset_index(drop=True)
    data["offense_formation"] = data["offense_formation"].fillna("UNKNOWN").astype(str)
    data[OUTCOME] = data[OUTCOME].astype(int)
    data["alignment_group"] = np.where(data["lined_up_position"].eq("T"), "T", "IOL")
    alignment = dominant_alignment(data)
    print("Cross-fitting context-only expected pressure by game...", flush=True)
    data["expected_pressure"], fold_labels = crossfit_expected_pressure(data)
    data["context_fold"] = fold_labels
    thresholds = fit_movement_thresholds(data, *THRESHOLD_DEFINITIONS["Primary"])
    classified = assign_movement_profiles(data, thresholds)
    profiles = add_alignment(build_player_profiles(classified), alignment)
    print("Player bootstrap intervals (2,000 resamples per association)...", flush=True)
    bootstrap = bootstrap_intervals(profiles)
    loo, loo_summary = leave_one_out(profiles)
    threshold, rates = threshold_sensitivity(data, alignment)
    situations = situational_sensitivity(classified, profiles, alignment)
    splits, split_summary = repeated_game_splits(data, alignment)
    opportunity_fields = PLAYER_PLAY_KEYS + [
        "lined_up_position", "season", "offense_formation", "pressure_flag", "expected_pressure",
        "context_fold", "favorable", "unfavorable", "movement_profile",
    ]
    return {
        "robustness_player_profiles.csv": profiles,
        "robustness_bootstrap_intervals.csv": bootstrap,
        "robustness_leave_one_player_out.csv": loo,
        "robustness_leave_one_out_summary.csv": loo_summary,
        "robustness_threshold_sensitivity.csv": threshold,
        "robustness_threshold_profile_rates.csv": rates,
        "robustness_situational_sensitivity.csv": situations,
        "robustness_repeated_game_splits.csv": splits,
        "robustness_game_split_summary.csv": split_summary,
        "effectiveness_opportunity_predictions.csv": classified[opportunity_fields],
        "mpb_position_thresholds.csv": thresholds.reset_index(),
    }
