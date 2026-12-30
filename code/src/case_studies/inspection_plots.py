"""Diagnostic plots, not the final submission figure storyboard."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CASE_STUDY_CONFIG, PLAYER_PLAY_KEYS
from src.features.combine.stages import sha256_file

CLEAN, PRESSURE = "#157c83", "#b94b40"
BLUE, NEUTRAL = "#294d77", "#64748b"
DRILL_NAMES = {"drop": "Pass Rush Drop", "wave": "Five-Yard Wave", "mirror": "Pass Protection Mirror"}
TRAIT_LABELS = ["Drop: early depth (yd)", "Mirror: lateral P90 (yd/s)",
                "Wave: braking (yd/s²)", "Wave: reacceleration (yd/s²)"]


def _save(fig, folder, filename, dpi):
    path = folder / filename
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Unsafe inspection plot path: {path}")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return sha256_file(path)


def _for_play(frames, row):
    mask = np.logical_and.reduce([frames[k].eq(row[k]) for k in PLAYER_PLAY_KEYS])
    return frames.loc[mask].sort_values("relative_time_s")


def _plot_path(ax, x, y, t, color, milestone_times=()):
    ax.plot(x, y, color=color, lw=2, marker=".", markersize=4)
    ax.scatter(x.iloc[0], y.iloc[0], marker="o", s=45, zorder=4, facecolors="white", edgecolors=color)
    ax.scatter(x.iloc[-1], y.iloc[-1], marker="s", color=color, s=35, zorder=4)
    for mark in milestone_times:
        if not np.isfinite(mark) or mark < t.min() or mark > t.max():
            continue
        i = int(np.argmin(np.abs(t.to_numpy() - mark)))
        ax.scatter(x.iloc[i], y.iloc[i], s=28, color=color, zorder=4)
        ax.annotate(f"{t.iloc[i]:.1f}s", (x.iloc[i], y.iloc[i]), xytext=(5, 5),
                    textcoords="offset points", fontsize=8)
    ax.grid(alpha=.22)
    ax.set_aspect("equal", adjustable="box")


def plot_nfl_pair(pair, context, frames):
    rows = context.loc[context["candidate_id"].eq(pair["candidate_id"])].set_index("side")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), gridspec_kw={"height_ratios": [1.3, 1]},
                             sharex="row", sharey="row", layout="constrained")
    for j, (side, color) in enumerate([("clean", CLEAN), ("pressure", PRESSURE)]):
        row = rows.loc[side]
        f = _for_play(frames, row)
        ax = axes[0, j]
        x, y, t = f["lateral_displacement"], f["retreat_depth"], f["relative_time_s"]
        _plot_path(ax, x, y, t, color, (0.5, 1.0))
        ax.axhline(0, color="#94a3b8", lw=.8, ls=":")
        ax.axvline(0, color="#94a3b8", lw=.8, ls=":")
        ax.set_title(f"{'No pressure allowed' if side == 'clean' else 'Pressure allowed'} | {row['joint_profile']}\n"
                     f"Game {int(row['game_id'])} · Play {int(row['play_id'])}", fontsize=11)
        ax.set_xlabel("Signed lateral displacement from snap (yd)")
        if j == 0:
            ax.set_ylabel("Signed retreat depth from snap (yd)")
        vel = axes[1, j]
        vel.plot(t, f["abs_lateral_velocity"], color=color, marker="o", ms=3)
        vel.axhline(row["nfl_1s_lateral_p90_abs_velocity"], color=color, ls="--", lw=1,
                   label=f"P90 = {row['nfl_1s_lateral_p90_abs_velocity']:.2f} yd/s")
        vel.legend(loc="upper right", fontsize=8)
        vel.set_xlabel("Seconds after snap")
        vel.set_xlim(0, 1.01)
        vel.grid(alpha=.22)
        if j == 0:
            vel.set_ylabel("Absolute lateral velocity (yd/s)")
        pressure_t = row["time_to_pressure_allowed"]
        vel.text(.02, .04, f"Depth: {row['nfl_1s_depth_gain']:.2f} yd\n"
                 f"Dropback: {row['dropback_duration']:.2f}s\n"
                 f"Down/distance: {row['down']} / {row['yards_to_go']}\n"
                 f"Pressure time: {pressure_t:.1f}s" if pd.notna(pressure_t) else
                 f"Depth: {row['nfl_1s_depth_gain']:.2f} yd\n"
                 f"Dropback: {row['dropback_duration']:.2f}s\n"
                 f"Down/distance: {row['down']} / {row['yards_to_go']}\nPressure time: n/a",
                 transform=vel.transAxes, fontsize=8, va="bottom",
                 bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88})
    # Equal data limits between paired paths; never compare independently autoscaled shapes.
    all_f = pd.concat([_for_play(frames, rows.loc[s]) for s in ("clean", "pressure")])
    for field, setter in [("lateral_displacement", "set_xlim"), ("retreat_depth", "set_ylim")]:
        lo, hi = all_f[field].min(), all_f[field].max()
        pad = max(.25, .15*(hi-lo))
        for ax in axes[0]:
            getattr(ax, setter)(lo-pad, hi+pad)
    fig.suptitle(f"{pair['display_name']} · {pair['lined_up_position']} · {pair['offense_formation']} · "
                 f"{int(pair['season'])} season\n"
                 "First second only · same player, one recorded rusher each · ○ snap / ■ 1.0s",
                 fontsize=13)
    return fig


def plot_player_recordings(player, tables):
    groups = []
    for drill in DRILL_NAMES:
        frames = tables[f"case_{drill}_frames.csv"]
        records = tables[f"case_{drill}_recording_features.csv"].set_index("recording_id")
        seg = tables[f"case_{drill}_segments.csv"].set_index("recording_id")
        for rid, f in frames.loc[frames["nfl_id"].eq(player["nfl_id"])].groupby("recording_id", sort=True):
            groups.append((drill, f.sort_values("elapsed_s"), records.loc[rid], seg.loc[rid]))
    if not groups:
        raise ValueError(f"No Combine recordings for approved player {player['nfl_id']}")
    fig, axes = plt.subplots(len(groups), 2, figsize=(11, 3.05*len(groups)), squeeze=False, layout="constrained")
    for (drill, f, rec, seg), (path, timeline) in zip(groups, axes):
        t = f["elapsed_s"]
        x, y = f["y_rel"], f["x_rel"]
        if drill == "drop":
            y = f["depth_recording"]
            onset = rec["onset_s"]
            markers = [onset, onset+1.0]
            # Keep all attempts, including sensitivity-flagged recordings.
            note = f"1s depth {rec['onset_1p0s_depth_gain']:.2f} yd · sensitivity flag {rec['sensitivity_flag']}"
            v = f["depth_velocity"]
            velocity_label = "Depth velocity (yd/s)"
        elif drill == "wave":
            onset = seg["movement_onset_s"]
            markers = [onset, seg["sprint_start_s"], seg["finish_time_s"]]
            note = (f"Median lateral braking / reaccel: {rec['lateral_braking_rate_median']:.2f} / "
                    f"{rec['lateral_reacceleration_rate_median']:.2f} yd/s² · {int(rec['lateral_reversals'])} lateral events")
            v = f["vy_coord_smooth"]
            velocity_label = "Smoothed signed lateral velocity (yd/s)"
        else:
            onset = seg["movement_onset_s"]
            markers = [onset, seg["terminal_start_s"], seg["finish_time_s"]]
            note = f"Mirror-phase lateral P90 {rec['mirror_lateral_p90_abs_velocity']:.2f} yd/s"
            v = f["vy_coord"]
            velocity_label = "Signed lateral velocity (yd/s)"
        _plot_path(path, x, y, t, BLUE, markers)
        path.set_xlabel("Recording-relative tracking y (yd)")
        path.set_ylabel("Recording-relative " + ("depth (yd; −x)" if drill == "drop" else "tracking x (yd)"))
        path.set_title(f"{DRILL_NAMES[drill]} · attempt {f['attempt'].iloc[0]}\n{note}", fontsize=9)
        timeline.plot(t, v, color=BLUE, lw=1.45)
        timeline.axhline(0, color="#999", lw=.7)
        if drill == "drop":
            if np.isfinite(onset):
                timeline.axvspan(onset, onset+1, color=CLEAN, alpha=.15, label="Onset + 1s")
        else:
            stop = markers[1]
            if np.isfinite([onset, stop]).all() and stop > onset:
                timeline.axvspan(onset, stop, color=CLEAN, alpha=.15,
                                 label="Multidirectional" if drill == "wave" else "Mirror phase")
                if drill == "wave":
                    events = tables["case_wave_reversal_events.csv"]
                    e = events.loc[events["recording_id"].eq(rec.name) & events["axis"].eq("lateral")]
                    for time in e["transition_time_s"]:
                        timeline.axvline(time, color="#a76c20", lw=.8, alpha=.65)
            if drill == "mirror":
                timeline.axhline(rec["mirror_lateral_p90_abs_velocity"], ls="--", color=CLEAN, lw=.8, label="± phase P90")
                timeline.axhline(-rec["mirror_lateral_p90_abs_velocity"], ls="--", color=CLEAN, lw=.8)
        for mark in markers:
            if np.isfinite(mark) and t.min() <= mark <= t.max():
                timeline.axvline(mark, color=NEUTRAL, ls=":", lw=.8)
        if timeline.get_legend_handles_labels()[0]:
            timeline.legend(loc="upper right", fontsize=8)
        timeline.grid(alpha=.2)
        timeline.set_xlabel("Seconds from recording start")
        timeline.set_ylabel(velocity_label, fontsize=9)
    fig.suptitle(f"{player['display_name']} · {int(player['draft_year'])} pre-draft {player['nfl_position']}\n"
                 "All available drill recordings · ○ first observation / ■ last observation\n"
                 "Estimated phase landmarks; no coach-cue, assignment or footwork inference", fontsize=13)
    return fig


def plot_translation(pair, tables):
    d = tables["case_translation_nfl_distributions.csv"]
    d = d.loc[d["candidate_id"].eq(pair["candidate_id"])]
    measure = "First-second depth gain (yd)" if pair["y_feature"] == "nfl_1s_depth_gain" else "Lateral P90 absolute velocity (yd/s)"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    colors = [NEUTRAL, CLEAN]
    names = [pair["a_display_name"], pair["b_display_name"]]
    combine_values = [pair["a_x_value"], pair["b_x_value"]]
    axes[0].barh([0, 1], combine_values, color=colors)
    axes[0].set_yticks([0, 1], names)
    axes[0].invert_yaxis()
    axes[0].set_title("Combine (player summary)")
    axes[0].set_xlabel(measure)
    for i, value in enumerate(combine_values):
        axes[0].text(value, i, f" {value:.2f}", va="center", fontsize=9)
    axes[0].set_xlim(0, max(combine_values)*1.2)
    for i, side in enumerate(("a", "b")):
        vals = np.sort(d.loc[d["side"].eq(side), "value"].to_numpy())
        med = np.median(vals)
        axes[1].step(vals, np.arange(1, len(vals)+1)/len(vals), where="post", color=colors[i],
                     label=f"{names[i]} (n={len(vals)}, median={med:.2f})")
        axes[1].axvline(med, color=colors[i], ls=":", lw=.9)
    axes[1].legend(fontsize=8)
    axes[1].set_xlabel(measure)
    axes[1].set_ylabel("Cumulative proportion of eligible opportunities")
    axes[1].set_title("NFL (all valid first-second opportunities)")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle(f"{int(pair['draft_year'])} pre-draft {pair['combine_position_group']} · selected descriptive contrast\n"
                 "Separate environments and task windows; no causal or predictive inference", fontsize=12)
    return fig


def plot_traits(pair):
    fig, ax = plt.subplots(figsize=(9.5, 4.3), layout="constrained")
    for j, (side, color) in enumerate([("a", NEUTRAL), ("b", CLEAN)]):
        for i, (feature, label) in enumerate(zip(CASE_STUDY_CONFIG["trait_features"], TRAIT_LABELS)):
            y = i + (-.13 if j == 0 else .13)
            pct = 100 * pair[f"{side}_{feature}__pctile"]
            raw = pair[f"{side}_{feature}"]
            n = pair[f"{side}_{feature}__reference_n"]
            ax.scatter(pct, y, color=color, s=55, label=pair[f"{side}_display_name"] if i == 0 else None)
            ax.annotate(f"{raw:.2f} (n={n})", (pct, y), xytext=(5 if pct <= 75 else -5, 0),
                        ha="left" if pct <= 75 else "right", va="center", textcoords="offset points", fontsize=8)
    ax.set_xlim(-2, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks(range(4), TRAIT_LABELS)
    ax.invert_yaxis()
    ax.set_ylim(3.5, -.5)
    ax.set_xlabel("Within-draft-class / pre-draft position percentile (magnitude, not grade)")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=9)
    fig.suptitle(f"{int(pair['draft_year'])} {pair['combine_position_group']} · descriptive trait profiles\n"
                 f"NFL support: {pair['a_display_name']} {int(pair['a_opportunities'])} opp / {int(pair['a_games'])} games; "
                 f"{pair['b_display_name']} {int(pair['b_opportunities'])} opp / {int(pair['b_games'])} games", fontsize=11)
    return fig


def build_inspection_plots(folder, selected, tables, dpi):
    plot_folder = folder / "plots"
    if plot_folder.is_symlink():
        raise ValueError("Refusing to write plots through symlink.")
    plot_folder.mkdir(exist_ok=True)
    rows = []
    def save(fig, name, kind, identifier, sources):
        digest = _save(fig, plot_folder, name, dpi)
        rows.append({"path": f"plots/{name}", "type": kind, "identifier": identifier,
                     "data_sources": "; ".join(sources), "sha256": digest,
                     "publication_figure": False})
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        for pair in selected["play_pairs"].to_dict("records"):
            cid = pair["candidate_id"]
            save(plot_nfl_pair(pair, tables["case_nfl_context.csv"], tables["case_nfl_first_second_frames.csv"]),
                 f"{cid}.png", "NFL matched play", cid,
                 ["case_nfl_context.csv", "case_nfl_first_second_frames.csv"])
        for player in tables["case_inspection_player_profiles.csv"].to_dict("records"):
            save(plot_player_recordings(player, tables), f"COMBINE-{int(player['nfl_id'])}.png",
                 "all Combine recordings", int(player["nfl_id"]),
                 [f"case_{d}_{stem}.csv" for d in DRILL_NAMES for stem in ("frames", "recording_features", "segments")]
                 + ["case_wave_reversal_events.csv"])
        for pair in selected["translation_pairs"].to_dict("records"):
            cid = pair["candidate_id"]
            save(plot_translation(pair, tables), f"{cid}.png", "translation distributions", cid,
                 ["case_inspection_translation_pairs.csv", "case_translation_nfl_distributions.csv"])
        for pair in selected["trait_pairs"].to_dict("records"):
            cid = pair["candidate_id"]
            save(plot_traits(pair), f"{cid}.png", "trait profile comparison", cid,
                 ["case_inspection_trait_pairs.csv"])
    return pd.DataFrame(rows)
