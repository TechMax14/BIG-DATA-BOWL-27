"""Read selected source columns without changing the original CSV files."""

from pathlib import Path

import pandas as pd

from config import CHUNK_SIZE


def load_csv(
    data_dir: Path,
    filename: str,
    columns: list[str],
    *,
    player_ids: set[int] | None = None,
    dtype: dict | None = None,
) -> pd.DataFrame:
    """Read the requested columns; optionally stream/filter by nfl_id."""
    path = data_dir / filename
    header = pd.read_csv(path, nrows=0)
    missing = sorted(set(columns) - set(header.columns))
    if missing:
        raise ValueError(f"{filename}: missing required columns {missing}")

    # Nullable integer identifiers preserve missingness and avoid float joins.
    types = {
        name: "Int64"
        for name in ("nfl_id", "game_id", "play_id", "draft_year", "season")
        if name in columns
    }
    types.update(dtype or {})
    options = dict(usecols=columns, dtype=types, low_memory=False)
    if player_ids is None:
        return pd.read_csv(path, **options)

    if "nfl_id" not in columns:
        raise ValueError("Filtering by player requires the nfl_id column.")
    parts = []
    with pd.read_csv(path, chunksize=CHUNK_SIZE, **options) as reader:
        for chunk in reader:
            selected = chunk.loc[chunk["nfl_id"].isin(player_ids)]
            if not selected.empty:
                parts.append(selected)
    if parts:
        return pd.concat(parts, ignore_index=True)
    return pd.read_csv(path, nrows=0, **options)
