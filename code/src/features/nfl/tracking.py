"""Stream each NFL season's required tracking columns by opportunity key. Source: 06_nfl_movement_exploration.ipynb, Cell 4."""

from pathlib import Path
from time import perf_counter

import pandas as pd

from config import CHUNK_SIZE, PLAYER_PLAY_KEYS

# Only the columns used by base movement are retained. Coordinates stay float32,
# as in the original NFL movement analysis, to preserve rounding and quantile behavior.
TRACKING_COLUMNS = PLAYER_PLAY_KEYS + ["time", "x", "y", "event"]
TRACKING_DTYPES = {
    "game_id": "int64", "play_id": "int64", "nfl_id": "Int64",
    "x": "float32", "y": "float32",
}


def extract_season_tracking(data_dir: Path, season: int, opportunities: pd.DataFrame):
    """Return raw eligible frames and coverage counts; no historical cache is read."""
    start = perf_counter()
    path = data_dir / f"game_tracking_{season}.csv"
    eligible = pd.MultiIndex.from_frame(opportunities[PLAYER_PLAY_KEYS])
    if eligible.has_duplicates:
        raise ValueError("Duplicate eligible tracking keys.")
    parts = []
    scanned = retained = 0
    with pd.read_csv(path, usecols=TRACKING_COLUMNS, dtype=TRACKING_DTYPES,
                     chunksize=CHUNK_SIZE) as reader:
        for number, chunk in enumerate(reader, 1):
            scanned += len(chunk)
            chunk = chunk.loc[chunk["nfl_id"].notna()]
            keys = pd.MultiIndex.from_frame(chunk[PLAYER_PLAY_KEYS])
            matched = chunk.loc[keys.isin(eligible)].copy()
            if not matched.empty:
                parts.append(matched)
                retained += len(matched)
            if number % 5 == 0:
                print(f"  Scanned {scanned:,} rows | retained {retained:,}", flush=True)
    if not parts:
        raise ValueError(f"No matching tracking frames for season {season}.")
    tracking = pd.concat(parts, ignore_index=True)
    del parts
    observed = pd.MultiIndex.from_frame(tracking[PLAYER_PLAY_KEYS].drop_duplicates())
    if not observed.difference(eligible).empty:
        raise ValueError(f"Unexpected tracking opportunity keys in {season}.")
    coverage = tracking.groupby(PLAYER_PLAY_KEYS, sort=False).agg(
        tracking_frames=("time", "size"), unique_timestamps=("time", "nunique")
    )
    stats = {
        "season": season,
        "eligible_opportunities": len(eligible),
        "tracked_opportunities": len(observed),
        "missing_opportunities": len(eligible.difference(observed)),
        "coverage_pct": 100 * len(observed) / len(eligible),
        "frames": len(tracking),
        "duplicate_timestamp_rows": int((coverage["tracking_frames"] - coverage["unique_timestamps"]).sum()),
        "raw_rows_scanned": scanned,
        "processing_seconds": perf_counter() - start,
    }
    return tracking, stats
