"""Review-only trajectory extraction. Reuse the production feature definitions."""
import numpy as np
import pandas as pd

from config import CASE_INSPECTION_CONFIG as CFG, PLAYER_PLAY_KEYS, NFL_TIME_TOLERANCE
from src.data_validation import require_unique_keys
from src.features.nfl.tracking import extract_season_tracking
from src.features.nfl.movement import calculate_season_movement, MEASURES
from src.features.combine.pass_rush_drop import align_drop_recordings, extract_drop_recording_features
from src.features.combine.five_yard_wave import (
    prepare_wave_phases, segment_wave_recordings, extract_wave_events,
    attach_reversal_counts, extract_wave_recording_features,
)
from src.features.combine.passpro_mirror import (
    prepare_mirror_phases, segment_mirror_recordings, extract_mirror_recording_features,
)

PAIR_SPECS = {
    "play_pairs": ("case_nfl_play_pairs.csv", ["nfl_id", "clean_game_id", "clean_play_id",
                                                "pressure_game_id", "pressure_play_id"]),
    "translation_pairs": ("case_translation_pairs.csv", ["a_nfl_id", "b_nfl_id"]),
    "trait_pairs": ("case_combine_trait_pairs.csv", ["a_nfl_id", "b_nfl_id"]),
    "effectiveness_pairs": ("case_effectiveness_counterexample_pairs.csv", ["a_nfl_id", "b_nfl_id"]),
}
DRILL_SPECS = {
    "drop": ("pass_rush_drop", "pass_rush_drop", "aligned_frames",
             ["onset_1p0s_depth_gain", "onset_s", "onset_sensitive_flag"]),
    "wave": ("5yard_wave", "five_yard_wave", "segmented_frames",
             ["lateral_braking_rate_median", "lateral_reacceleration_rate_median",
              "movement_onset_s", "valid_segmentation", "lateral_reversals"]),
    "mirror": ("passpro_mirror", "passpro_mirror", "segmented_frames",
               ["mirror_lateral_p90_abs_velocity", "movement_onset_s",
                "terminal_start_s", "valid_segmentation"]),
}
PLAYER_METRICS = {
    "drop": ["drop_onset_1p0s_depth_gain"],
    "wave": ["wave_lateral_braking_rate_median", "wave_lateral_reacceleration_rate_median"],
    "mirror": ["mirror_lateral_p90_abs_velocity"],
}


def resolve_shortlist(tables, config=CFG):
    """Resolve exact approved IDs and reject changed or missing identities."""
    selected = {}
    for kind, (filename, identity) in PAIR_SPECS.items():
        source = tables[filename]
        require_unique_keys(source, ["candidate_id"], filename)
        lookup = source.set_index("candidate_id")
        rows = []
        for item in config[kind]:
            candidate_id, *expected = item
            if candidate_id not in lookup.index:
                raise ValueError(f"Approved candidate missing: {candidate_id}; review 08A before proceeding.")
            row = lookup.loc[candidate_id]
            if row[identity].tolist() != expected:
                raise ValueError(f"Approved identity changed: {candidate_id}; review shortlist before proceeding.")
            rows.append(candidate_id)
        if len(rows) != len(set(rows)):
            raise ValueError(f"Duplicate approved IDs: {kind}")
        selected[kind] = lookup.loc[rows].reset_index()
    return selected


def selected_player_ids(selected):
    ids = set(selected["play_pairs"]["nfl_id"].astype(int))
    for name in ("translation_pairs", "trait_pairs", "effectiveness_pairs"):
        for side in ("a", "b"):
            ids.update(selected[name][f"{side}_nfl_id"].astype(int))
    return ids


def play_requests(pairs):
    rows = []
    for pair in pairs.to_dict("records"):
        for side in ("clean", "pressure"):
            rows.append({"candidate_id": pair["candidate_id"], "side": side,
                         "case": pair["case"], "game_id": int(pair[f"{side}_game_id"]),
                         "play_id": int(pair[f"{side}_play_id"]), "nfl_id": int(pair["nfl_id"]),
                         "joint_profile": pair[f"{side}_joint_profile"],
                         "candidate_pressure_flag": pair[f"{side}_pressure_flag"]})
    return pd.DataFrame(rows)


def check_fields(actual, reference, keys, fields, label):
    """One auditable row per checked source field, with exact key coverage."""
    require_unique_keys(actual, keys, label)
    require_unique_keys(reference, keys, label + " reference")
    a, b = actual.set_index(keys), reference.set_index(keys)
    if set(a.index) != set(b.index):
        raise ValueError(f"{label}: source key membership differs.")
    b = b.reindex(a.index)
    result = []
    for field in fields:
        x, y = a[field], b[field]
        if pd.api.types.is_bool_dtype(x) or pd.api.types.is_bool_dtype(y):
            same = (x.eq(y).fillna(False) | (x.isna() & y.isna())).to_numpy(dtype=bool)
            max_diff = np.nan
        elif pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float, na_value=np.nan), y.to_numpy(dtype=float, na_value=np.nan)
            same = np.isclose(xv, yv, atol=CFG["numeric_atol"], rtol=CFG["numeric_rtol"], equal_nan=True)
            finite = np.isfinite(xv) & np.isfinite(yv)
            max_diff = np.max(np.abs(xv[finite] - yv[finite])) if finite.any() else np.nan
        else:
            same = (x.astype("string").eq(y.astype("string")).fillna(False) |
                    (x.isna() & y.isna())).to_numpy(dtype=bool)
            max_diff = np.nan
        result.append({"dataset": label, "field": field, "keys_checked": len(a),
                       "mismatches": int((~same).sum()), "max_abs_diff": max_diff,
                       "status": "PASS" if same.all() else "MISMATCH"})
        if not same.all():
            print(f"[MISMATCH] {label}: {field}; examples {list(a.index[~same][:3])}", flush=True)
    return pd.DataFrame(result)


def require_pass(checks):
    bad = checks.loc[checks["status"].ne("PASS")]
    if not bad.empty:
        raise ValueError("Case inspection parity failed; inspect mismatches above. No final case accepted.")


def nfl_plot_frames(tracking, recomputed):
    """The same snap-relative signed coordinates as the audited NFL stage."""
    meta = recomputed[PLAYER_PLAY_KEYS + ["snap_time", "snap_x", "snap_y", "play_direction"]].copy()
    f = tracking.merge(meta, on=PLAYER_PLAY_KEYS, validate="many_to_one")
    f["timestamp"] = pd.to_datetime(f["time"], errors="coerce")
    f["relative_time_s"] = (f["timestamp"] - pd.to_datetime(f["snap_time"])).dt.total_seconds()
    f = f.loc[f["relative_time_s"].between(0, CFG["window_s"] + NFL_TIME_TOLERANCE)].copy()
    f["direction_sign"] = f["play_direction"].astype(str).str.lower().str.strip().map({"right": 1, "left": -1})
    f["retreat_depth"] = -f["direction_sign"] * (f["x"] - f["snap_x"])
    f["lateral_displacement"] = f["direction_sign"] * (f["y"] - f["snap_y"])
    f = f.sort_values(PLAYER_PLAY_KEYS + ["relative_time_s"])
    require_unique_keys(f, PLAYER_PLAY_KEYS + ["relative_time_s"], "NFL first-second plot frames")
    g = f.groupby(PLAYER_PLAY_KEYS, sort=False)
    f["abs_lateral_velocity"] = g["lateral_displacement"].diff().abs() / g["relative_time_s"].diff()
    if not g.size().eq(11).all() or len(g) != len(recomputed):
        raise ValueError("Expected 11 observed frames per approved first-second trajectory.")
    return f


def extract_nfl_cases(data_dir, opportunities, features, pairs):
    requests = play_requests(pairs)
    keys = requests[PLAYER_PLAY_KEYS].drop_duplicates()
    meta = keys.merge(opportunities, on=PLAYER_PLAY_KEYS, how="left", validate="one_to_one", indicator=True)
    if not meta["_merge"].eq("both").all():
        raise ValueError("Approved NFL play not present in current raw-derived eligible opportunities.")
    meta = meta.drop(columns="_merge")
    expected = keys.merge(features, on=PLAYER_PLAY_KEYS, validate="one_to_one", how="left")
    if not expected["nfl_1s_pre_pressure_valid"].eq(True).all():
        raise ValueError("Approved NFL play is not first-second pre-pressure eligible.")
    frames, raws, values, cover = [], [], [], []
    for season, subset in meta.groupby("season", sort=True):
        print(f"Scanning {int(season)} tracking for {len(subset)} approved player-plays...", flush=True)
        raw, stats = extract_season_tracking(data_dir, int(season), subset)
        if stats["missing_opportunities"] or stats["duplicate_timestamp_rows"]:
            raise ValueError(f"Missing or duplicate tracking frames for approved plays: {stats}")
        calc, _ = calculate_season_movement(subset, raw, int(season))
        if not calc["nfl_1s_pre_pressure_valid"].eq(True).all():
            raise ValueError("Raw trajectory no longer meets the audited one-second eligibility rules.")
        frames.append(nfl_plot_frames(raw, calc))
        raws.append(raw.assign(season=int(season)))
        values.append(calc)
        cover.append(stats)
    actual = pd.concat(values, ignore_index=True)
    f = pd.concat(frames, ignore_index=True)
    fields = [c for c in actual if c.startswith("nfl_1s_")] + ["snap_event_count", "snap_x", "snap_y", "recorded_end_time_s"]
    parity = check_fields(actual, expected, PLAYER_PLAY_KEYS, fields, "NFL first-second raw reconstruction")
    # Plot path itself must yield the audited depth and quantile, not just the feature table.
    reconstructed = f.groupby(PLAYER_PLAY_KEYS).agg(
        nfl_1s_depth_gain=("retreat_depth", "last"),
        nfl_1s_lateral_p90_abs_velocity=("abs_lateral_velocity", lambda s: s.quantile(.9)),
    ).reset_index()
    plot_parity = check_fields(reconstructed, expected, PLAYER_PLAY_KEYS,
                               ["nfl_1s_depth_gain", "nfl_1s_lateral_p90_abs_velocity"], "NFL plotted path")
    if not pd.to_datetime(actual["snap_time"]).eq(pd.to_datetime(
        expected.set_index(PLAYER_PLAY_KEYS)["snap_time"].reindex(pd.MultiIndex.from_frame(actual[PLAYER_PLAY_KEYS]))
    ).reset_index(drop=True)).all():
        raise ValueError("Reconstructed snap timestamps differ.")
    require_pass(pd.concat([parity, plot_parity]))
    context = requests.merge(meta, on=PLAYER_PLAY_KEYS, validate="many_to_one")
    context = context.merge(actual[PLAYER_PLAY_KEYS + ["snap_time"] + fields], on=PLAYER_PLAY_KEYS, validate="many_to_one")
    if not context["pressure_flag"].eq(context["candidate_pressure_flag"]).all():
        raise ValueError("Pressure label changed from candidate table.")
    return ({"case_nfl_context.csv": context,
             "case_nfl_first_second_frames.csv": f,
             "case_nfl_raw_player_frames.csv": pd.concat(raws, ignore_index=True),
             "case_nfl_tracking_coverage.csv": pd.DataFrame(cover),
             "case_nfl_play_requests.csv": requests}, pd.concat([parity, plot_parity], ignore_index=True))


def rebuild_combine_drill(movement, drill):
    """Call the same phase and feature functions as the production drill stages."""
    if drill == "drop":
        frames, alignment = align_drop_recordings(movement)
        records = extract_drop_recording_features(frames, alignment)
        return frames, records, alignment, None
    if drill == "wave":
        phase, summary = prepare_wave_phases(movement)
        frames, segments = segment_wave_recordings(phase, summary)
        _, events = extract_wave_events(frames)
        segments = attach_reversal_counts(segments, events)
        records = extract_wave_recording_features(frames, segments, events)
        return frames, records, segments, events
    if drill == "mirror":
        phase = prepare_mirror_phases(movement)
        frames, segments = segment_mirror_recordings(phase)
        records, _, events = extract_mirror_recording_features(frames, segments)
        return frames, records, segments, events
    raise ValueError(f"Unknown drill: {drill}")


def combine_player_values(records, drill):
    """Use all recordings (Drop median; one Wave/Mirror recording per player)."""
    raw = PLAYER_METRICS[drill]
    cols = [f.removeprefix(drill + "_") for f in raw] if drill in ("drop", "wave") else raw
    if drill != "drop":
        require_unique_keys(records, ["nfl_id"], f"{drill} one-recording eligibility")
    return records.groupby("nfl_id")[cols].median().rename(columns=dict(zip(cols, raw))).reset_index()


def translation_distributions(features, pairs):
    """Every eligible opportunity, not a cherry-picked representative NFL play."""
    values, summaries, checks = [], [], []
    for pair in pairs.to_dict("records"):
        field = pair["y_feature"]
        if not field.startswith("nfl_1s_"):
            raise ValueError("This inspection shortlist expects first-second translation mappings.")
        for side in ("a", "b"):
            player = int(pair[f"{side}_nfl_id"])
            f = features.loc[features["nfl_id"].eq(player) & features["nfl_1s_pre_pressure_valid"].eq(True) &
                            features[field].notna(), PLAYER_PLAY_KEYS + ["lined_up_position", "season", field]].copy()
            f = f.rename(columns={field: "value"})
            f["candidate_id"] = pair["candidate_id"]
            f["feature"] = field
            f["side"] = side
            f["display_name"] = pair[f"{side}_display_name"]
            median, n = f["value"].median(), len(f)
            ok = n == pair[f"{side}_nfl_feature_valid_n"] and np.isclose(median, pair[f"{side}_y_value"],
                    atol=CFG["numeric_atol"], rtol=CFG["numeric_rtol"])
            checks.append({"dataset": "translation NFL distribution", "field": pair["candidate_id"] + ":" + side,
                           "keys_checked": n, "mismatches": int(not ok), "max_abs_diff": abs(median-pair[f"{side}_y_value"]),
                           "status": "PASS" if ok else "MISMATCH"})
            summaries.append({"candidate_id": pair["candidate_id"], "side": side, "nfl_id": player,
                              "display_name": pair[f"{side}_display_name"], "feature": field, "n": n,
                              "median": median, "q25": f["value"].quantile(.25), "q75": f["value"].quantile(.75)})
            values.append(f)
    check = pd.DataFrame(checks)
    require_pass(check)
    return pd.concat(values, ignore_index=True), pd.DataFrame(summaries), check
