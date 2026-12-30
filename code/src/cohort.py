"""Reproduce Audit 01 player eligibility from four raw source datasets."""

from pathlib import Path

import pandas as pd

from config import MIN_OPPORTUNITIES, MIRROR_DRILL, OL_POSITIONS, WAVE_DRILL
from src.data_loading import load_csv
from src.data_validation import normalize_binary, require_unique_keys

PLAYER_COLUMNS = ["nfl_id", "display_name", "draft_year", "nfl_position"]
COHORT_COLUMNS = PLAYER_COLUMNS + [
    "has_wave", "has_mirror", "has_both",
    "opportunities", "pressures_allowed", "pressure_rate",
    "seasons_observed", "primary_eligible",
]


def build_cohort(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Construct eligibility and return full cohort, primary cohort, and audit counts."""
    print("Loading player metadata...")
    players = load_csv(data_dir, "players.csv", PLAYER_COLUMNS)
    require_unique_keys(players, ["nfl_id"], "players")
    ol = players.loc[players["nfl_position"].isin(OL_POSITIONS)].copy()
    ids = set(ol["nfl_id"].astype(int))
    if not ids:
        raise ValueError("No C/G/T prospects in players.csv.")

    # Audit 01 Cells 4–5: count player/drill presence, not repetitions.
    print("Checking Combine drill coverage...")
    tracking = load_csv(
        data_dir, "combine_tracking.csv", ["nfl_id", "drill_name"], player_ids=ids
    )
    names = tracking["drill_name"].str.replace("-", "_", regex=False)
    ol["has_wave"] = ol["nfl_id"].isin(tracking.loc[names.eq(WAVE_DRILL), "nfl_id"])
    ol["has_mirror"] = ol["nfl_id"].isin(tracking.loc[names.eq(MIRROR_DRILL), "nfl_id"])
    ol["has_both"] = ol["has_wave"] & ol["has_mirror"]

    # Audit 01 Cells 6–8: first reconstruct the historical eligibility denominator.
    # The NFL movement stage's additional possession/rusher conditions will be applied separately.
    print("Loading games and filtering player-play metadata...")
    games = load_csv(data_dir, "games.csv", ["game_id", "season", "season_type"])
    require_unique_keys(games, ["game_id"], "games")
    plays = load_csv(
        data_dir, "player_play.csv",
        ["game_id", "play_id", "nfl_id", "lined_up_position",
         "pressure_allowed", "play_nullified_by_penalty"],
        player_ids=ids, dtype={"pressure_allowed": "string"},
    )
    plays = plays.merge(games, on="game_id", how="left", validate="many_to_one")
    if plays[["season", "season_type"]].isna().any(axis=None):
        raise ValueError("OL player-play rows have missing or unmatched game metadata.")

    regular = plays.loc[plays["season_type"].eq("REG")].copy()
    require_unique_keys(regular, ["game_id", "play_id", "nfl_id"], "regular OL player-play")
    eligible = regular.loc[
        regular["lined_up_position"].isin(OL_POSITIONS)
        & regular["pressure_allowed"].notna()
        & regular["play_nullified_by_penalty"].eq("N")
    ].copy()

    eligible["pressure_event"] = normalize_binary(eligible["pressure_allowed"], "pressure_allowed")

    outcomes = eligible.groupby("nfl_id", sort=True).agg(
        opportunities=("pressure_event", "size"),
        pressures_allowed=("pressure_event", "sum"),
        seasons_observed=("season", "nunique"),
    ).reset_index()
    outcomes["pressure_rate"] = outcomes["pressures_allowed"] / outcomes["opportunities"]

    full = ol.merge(outcomes, on="nfl_id", how="left", validate="one_to_one")
    for field in ("opportunities", "pressures_allowed"):
        full[field] = full[field].fillna(0).astype(int)
    # Preserve the audit's missing season count and pressure rate for zero exposure.
    full["primary_eligible"] = full["has_wave"] & full["opportunities"].ge(MIN_OPPORTUNITIES)

    full = full[COHORT_COLUMNS].copy()
    primary = full.loc[full["primary_eligible"]].copy()
    require_unique_keys(full, ["nfl_id"], "eligibility cohort")
    require_unique_keys(primary, ["nfl_id"], "primary cohort")

    counts = {
        "all_ol_players": len(full),
        "wave_players": int(full["has_wave"].sum()),
        "mirror_players": int(full["has_mirror"].sum()),
        "both_drills_players": int(full["has_both"].sum()),
        "all_ol_eligible_opportunities": len(eligible),
        "players_with_nfl_outcomes": int(full["opportunities"].gt(0).sum()),
        "players_with_100_opportunities": int(full["opportunities"].ge(MIN_OPPORTUNITIES).sum()),
        "primary_players": len(primary),
        "primary_opportunities": int(primary["opportunities"].sum()),
        "primary_pressures": int(primary["pressures_allowed"].sum()),
    }
    return full, primary, counts
