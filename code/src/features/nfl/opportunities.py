"""Construct the NFL evaluated pass-protection population. Source: 06_nfl_movement_exploration.ipynb, Cells 1–3."""

from pathlib import Path

import pandas as pd

from config import OL_POSITIONS, PLAYER_PLAY_KEYS, SEASONS
from src.data_loading import load_csv
from src.data_validation import require_unique_keys

# Exact metadata columns used for the original NFL movement context join (Notebook 06, Cell 6).
FEATURE_METADATA = PLAYER_PLAY_KEYS + [
    "season", "play_direction", "dropback_duration", "pressure_flag",
    "time_to_pressure_allowed", "lined_up_position", "pass_rushers_encountered",
    "offense_formation",
]
# Retain context needed for later case selection; do not include all 64 raw columns.
PLAY_COLUMNS = PLAYER_PLAY_KEYS + [
    "team_abbr", "possession_team", "lined_up_position", "play_direction",
    "play_nullified_by_penalty", "pass_rushers_encountered", "pressure_allowed",
    "dropback_duration", "time_to_pressure_allowed", "offense_formation",
    "pass_result", "down", "yards_to_go", "play_description", "quarter", "game_clock",
]


def build_opportunities(data_dir: Path, primary: pd.DataFrame):
    """Select evaluated opportunities using the NFL movement eligibility definition."""
    require_unique_keys(primary, ["nfl_id"], "primary cohort")
    ids = set(primary["nfl_id"].astype(int))
    if not ids:
        raise ValueError("Primary cohort is empty.")
    meta = primary[["nfl_id", "display_name", "draft_year", "nfl_position"]]
    games = load_csv(data_dir, "games.csv", [
        "game_id", "season", "season_type", "week", "home_team_abbr", "visitor_team_abbr",
    ])
    require_unique_keys(games, ["game_id"], "games")
    base = load_csv(data_dir, "player_play.csv", PLAY_COLUMNS,
                    player_ids=ids, dtype={"pressure_allowed": "string"})
    require_unique_keys(base, PLAYER_PLAY_KEYS, "unfiltered cohort player-play")
    base = (base.merge(meta, on="nfl_id", validate="many_to_one", how="left")
                .merge(games, on="game_id", validate="many_to_one", how="left"))
    if base[["season", "season_type", "draft_year"]].isna().any(axis=None):
        raise ValueError("NFL opportunities: missing or unmatched game/player metadata.")

    # Normalize outcomes but do not fill missing/non-evaluated outcomes as zero.
    text = base["pressure_allowed"].astype("string").str.strip().str.lower()
    pressure = text.map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    if (text.notna() & pressure.isna()).any():
        raise ValueError("NFL opportunities: unrecognized observed pressure label.")
    base["pressure_flag"] = pressure.astype("Int8")

    # Preserve the original filter order, including zero (but not missing) rushers.
    steps = [
        ("Regular season", "regular_season", base["season_type"].eq("REG")),
        ("Offensive possession team", "offensive_possession", base["team_abbr"].eq(base["possession_team"])),
        ("C / G / T alignment", "ol_alignment", base["lined_up_position"].isin(OL_POSITIONS)),
        ("Non-nullified play", "non_nullified", base["play_nullified_by_penalty"].eq("N")),
        ("Pass-protection evaluation", "passpro_evaluated", base["pass_rushers_encountered"].notna()),
    ]
    counts = {"unfiltered_player_plays": len(base)}
    active = pd.Series(True, index=base.index)
    rows = [{"stage": "Unfiltered cohort", "players": base["nfl_id"].nunique(),
             "player_plays": len(base), "removed": 0}]
    for label, metric, condition in steps:
        before = int(active.sum())
        active &= condition.fillna(False)
        selected = base.loc[active]
        counts[metric] = len(selected)
        rows.append({"stage": label, "players": selected["nfl_id"].nunique(),
                     "player_plays": len(selected), "removed": before - len(selected)})

    opportunities = base.loc[active].copy().reset_index(drop=True)
    require_unique_keys(opportunities, PLAYER_PLAY_KEYS, "NFL opportunities")
    if opportunities.empty:
        raise ValueError("NFL opportunities: no evaluated opportunities.")
    if opportunities["pressure_flag"].isna().any():
        raise ValueError("NFL opportunities: evaluated opportunities with missing pressure outcomes; review denominator.")
    opportunities["position_group"] = opportunities["lined_up_position"].map({"C": "IOL", "G": "IOL", "T": "T"})
    opportunities["nfl_experience_year"] = opportunities["season"] - opportunities["draft_year"] + 1
    if not opportunities["nfl_experience_year"].ge(1).all():
        raise ValueError("NFL opportunities: eligible opportunity before player draft year.")
    if not opportunities["season"].isin(SEASONS).all():
        raise ValueError("NFL opportunities: eligible opportunity outside configured tracking seasons.")

    counts.update({
        "eligible_players": opportunities["nfl_id"].nunique(),
        "distinct_plays": len(opportunities[["game_id", "play_id"]].drop_duplicates()),
        "games": opportunities["game_id"].nunique(),
        "pressures": int(opportunities["pressure_flag"].sum()),
        "zero_rusher_opportunities": int(opportunities["pass_rushers_encountered"].eq(0).sum()),
        **{f"season_{s}": int(opportunities["season"].eq(s).sum()) for s in SEASONS},
    })
    return opportunities, pd.DataFrame(rows), counts
