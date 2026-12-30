# Competition data

Obtain input files through the official [NFL Big Data Bowl 2027 data page](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data), after accepting the applicable competition terms.

The original data is not shipped in the repository. Do not commit it or distribute it through Git.

Either place the nine nonempty CSVs in the ignored local `data/competition/` folder or point the runner at any authorized external folder:

```bash
python main.py --mode check --data-dir /path/to/competition/data
```

Required files:

- `combine_results.csv`
- `combine_tracking.csv`
- `game_tracking_2023.csv`
- `game_tracking_2024.csv`
- `game_tracking_2025.csv`
- `games.csv`
- `player_career_successes.csv`
- `player_play.csv`
- `players.csv`

The original production pipeline writes its generated feature CSVs, audits, analysis and models to the local, ignored `outputs/pipeline/` workspace. Keep that structure intact because the stages share verified cache paths and lineage manifests. The ignored `data/processed/` folder is reserved for optional derived-data exports, not required for the current pipeline. Do not upload generated player-level datasets or bulk feature caches.
