"""F01 and F02: publication figures using audited NFL case and population data."""
import numpy as np
import pandas as pd

from config import PLAYER_PLAY_KEYS, PROFILE_LEVELS, WINDOW_ANCHORS, NFL_TIME_TOLERANCE
from src.data_validation import require_unique_keys
from src.visualization.style import (
    plt, INK, MUTED, GRID, PAPER, PANEL, TEAL, BRICK,
    publication_context, heading, footer, clean_axes, pressure_cmap,
)
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MultipleLocator

F01 = "F01_nfl_first_second"
F02 = "F02_joint_movement_pressure"


def select_f01(context, frames, pair):
    """Return exact approved two plays and measured paths, checking endpoints/P90."""
    cid = pair["candidate_id"]
    rows = context.loc[context["candidate_id"].eq(cid)].copy()
    require_unique_keys(rows, ["side"], "F01 context")
    if set(rows["side"]) != {"clean", "pressure"}:
        raise ValueError("F01 requires both approved play contexts.")
    rows = rows.set_index("side").loc[["clean", "pressure"]].reset_index()
    paths = []
    for row in rows.to_dict("records"):
        side = row["side"]
        expected = [int(pair[f"{side}_game_id"]), int(pair[f"{side}_play_id"]), int(pair["nfl_id"])]
        if [int(row[k]) for k in PLAYER_PLAY_KEYS] != expected:
            raise ValueError("F01 play identity differs from the selected pair.")
        if bool(row["pressure_flag"]) != (side == "pressure") or not bool(row["nfl_1s_pre_pressure_valid"]):
            raise ValueError("F01 pressure attribution/first-second eligibility differs.")
        mask = np.logical_and.reduce([frames[k].eq(row[k]) for k in PLAYER_PLAY_KEYS])
        p = frames.loc[mask, [*PLAYER_PLAY_KEYS, "relative_time_s", "lateral_displacement",
                             "retreat_depth", "abs_lateral_velocity"]].sort_values("relative_time_s").copy()
        if len(p) != 11 or not np.allclose(p["relative_time_s"], np.arange(11)/10, atol=NFL_TIME_TOLERANCE, rtol=0):
            raise ValueError("F01 requires eleven observed tracking frames from snap to 1 second.")
        xy = p[["lateral_displacement", "retreat_depth"]].to_numpy()
        if not np.isfinite(xy).all() or not np.allclose(xy[0], 0, atol=1e-7):
            raise ValueError("F01 path must be finite and snap-relative.")
        if not np.isclose(xy[-1, 1], row["nfl_1s_depth_gain"], atol=1e-6, rtol=1e-7):
            raise ValueError("F01 path depth differs from audited context.")
        velocities = p["abs_lateral_velocity"].iloc[1:].to_numpy()
        check_vel = np.abs(np.diff(xy[:, 0])) / np.diff(p["relative_time_s"])
        if not np.allclose(velocities, check_vel, atol=1e-6, rtol=1e-7):
            raise ValueError("F01 lateral velocity does not match plotted path.")
        if not np.isclose(np.quantile(velocities, .9), row["nfl_1s_lateral_p90_abs_velocity"], atol=1e-6):
            raise ValueError("F01 lateral velocity P90 differs from audited context.")
        paths.append(p.assign(side=side, candidate_id=cid))
    if any(rows[k].nunique() != 1 for k in ["nfl_id", "game_id", "lined_up_position",
                                             "offense_formation", "season", "pass_rushers_encountered"]):
        raise ValueError("F01 matching context changed.")
    return rows, pd.concat(paths, ignore_index=True)


def build_f02_data(standardized, observed):
    """Exactly the pooled joint interaction estimates, joined to observed support."""
    keys = ["position", "depth_group", "lateral_group"]
    std = standardized.loc[standardized["model"].eq("Joint interaction")
                           & standardized["position"].eq("All")].copy()
    obs = observed.loc[observed["position"].eq("All")].copy()
    require_unique_keys(std, keys, "F02 standardized estimates")
    require_unique_keys(obs, keys, "F02 observed profiles")
    expected = {(d, l) for d in PROFILE_LEVELS for l in PROFILE_LEVELS}
    if set(zip(std.depth_group, std.lateral_group)) != expected or set(zip(obs.depth_group, obs.lateral_group)) != expected:
        raise ValueError("F02 must contain exactly the nine pooled cells.")
    table = std.merge(obs, on=keys, validate="one_to_one")
    for a, b in [("observed_opportunities", "opportunities"),
                 ("observed_pressures", "pressures"), ("observed_players", "players")]:
        if not table[a].eq(table[b]).all():
            raise ValueError(f"F02 model support differs from observed profiles: {a}.")
    if table["opportunities"].sum() != WINDOW_ANCHORS["primary_1s_opportunities"] or (
        table["pressures"].sum() != WINDOW_ANCHORS["primary_1s_pressures"]
    ):
        raise ValueError("F02 primary population counts differ.")
    if not table["standardized_pressure_pct"].between(0, 100).all():
        raise ValueError("F02 standardized probabilities are invalid.")
    if not np.allclose(table["pressure_rate_pct"], 100*table.pressures/table.opportunities, atol=1e-8):
        raise ValueError("F02 observed rate inconsistent with support.")
    order = {k: i for i, k in enumerate(PROFILE_LEVELS)}
    return table.sort_values(["depth_group", "lateral_group"], key=lambda s: s.map(order)).reset_index(drop=True)


def _card(ax, y, row, color):
    # In axes coordinates; fixed panel positions keep labels clear at export size.
    ax.add_patch(FancyBboxPatch((.005, y), .99, .435, boxstyle="round,pad=.008,rounding_size=.027",
                               transform=ax.transAxes, linewidth=0, facecolor=PANEL, clip_on=False))
    ax.add_patch(Rectangle((.005, y+.02), .014, .395, transform=ax.transAxes, facecolor=color, linewidth=0))
    title = "NO PRESSURE ATTRIBUTED" if row.side == "clean" else "PRESSURE ATTRIBUTED"
    ax.text(.052, y+.382, title, color=color, weight="bold", fontsize=10, va="top", transform=ax.transAxes)
    profile = row.joint_profile.split("/")
    ax.text(.052, y+.316, f"{profile[0]} relative depth · {profile[1].lower()} lateral mobility",
            fontsize=10, color=INK, va="top", transform=ax.transAxes)
    depth = row.nfl_1s_depth_gain
    lateral = row.nfl_1s_lateral_p90_abs_velocity
    ax.text(.052, y+.242, f"{depth:+.2f} yd", fontsize=20, fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(.55, y+.242, f"{lateral:.2f} yd/s", fontsize=20, fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(.052, y+.134, "Retreat depth", va="top", fontsize=9.5, color=MUTED, transform=ax.transAxes)
    ax.text(.55, y+.134, "Lateral velocity P90", va="top", fontsize=9.5, color=MUTED, transform=ax.transAxes)
    pt = f" · Pressure at {row.time_to_pressure_allowed:.1f}s" if pd.notna(row.time_to_pressure_allowed) else ""
    ax.text(.052, y+.055, f"Play {int(row.play_id)} · Down {int(row.down)} & {int(row.yards_to_go)} · Dropback {row.dropback_duration:.2f}s{pt}",
            va="center", fontsize=8.3, color=MUTED, transform=ax.transAxes)


def plot_f01(rows, paths):
    with publication_context():
        fig = plt.figure(figsize=(11.4, 6.25))
        a = rows.iloc[0]
        heading(fig, "F01  /  NFL MOVEMENT", "Same blocker, two different first seconds",
                f"{a.display_name}  |  {int(a.season)} Week {int(a.week)}, {a.team_abbr} vs "
                f"{a.visitor_team_abbr if a.team_abbr == a.home_team_abbr else a.home_team_abbr}  |  "
                f"Tackle · {str(a.offense_formation).title()} · one recorded rusher per opportunity")
        ax = fig.add_axes([.105, .192, .43, .595])
        info = fig.add_axes([.59, .19, .355, .60])
        info.set_axis_off()
        clean_axes(ax)
        ax.axhline(0, color=MUTED, lw=1, linestyle="--", zorder=1)
        ax.axvline(0, color=MUTED, lw=1, linestyle="--", zorder=1)
        # One common origin/scale for both observed trajectories.
        for row, color in zip(rows.itertuples(index=False), [TEAL, BRICK]):
            p = paths.loc[paths["side"].eq(row.side)]
            x, y = p["lateral_displacement"].to_numpy(), p["retreat_depth"].to_numpy()
            ax.plot(x, y, color=color, lw=2.8, marker="o", markersize=3.4, zorder=3)
            mid = int(np.argmin(np.abs(p["relative_time_s"].to_numpy()-.5)))
            ax.scatter(x[mid], y[mid], color=color, s=39, zorder=4, edgecolors=PAPER, linewidths=.8)
            ax.scatter(x[-1], y[-1], color=color, s=70, marker="s", zorder=5,
                       edgecolors=PAPER, linewidths=.8)
            ax.annotate("", xy=(x[8], y[8]), xytext=(x[6], y[6]),
                        arrowprops={"arrowstyle":"-|>", "color":color, "lw":1.4, "mutation_scale":16},
                        zorder=4)
            ax.annotate("0.5s", (x[mid], y[mid]), xytext=(6, 8), textcoords="offset points",
                        fontsize=9, color=color, fontweight="bold")
            ax.annotate("1.0s", (x[-1], y[-1]), xytext=(7, 7), textcoords="offset points",
                        fontsize=10, color=color, fontweight="bold")
        ax.scatter(0, 0, facecolor=PAPER, edgecolor=INK, s=78, zorder=6, linewidth=1.6)
        ax.annotate("Snap", (0,0), xytext=(-7,-16), textcoords="offset points", ha="right",
                    fontsize=9.5, color=INK, fontweight="bold")
        lo_x, hi_x = paths.lateral_displacement.min(), paths.lateral_displacement.max()
        lo_y, hi_y = paths.retreat_depth.min(), paths.retreat_depth.max()
        ax.set_xlim(min(lo_x, 0)-.5, max(hi_x, 0)+.55)
        ax.set_ylim(min(lo_y, 0)-.45, max(hi_y, 0)+.4)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MultipleLocator(.5))
        ax.yaxis.set_major_locator(MultipleLocator(.5))
        ax.set_xlabel("Signed lateral displacement (yd)", labelpad=8)
        ax.set_ylabel("Signed retreat depth (yd)", labelpad=8)
        ax.text(.02, 1.025, "Observed positions · 0–1.0s after snap", transform=ax.transAxes,
                fontsize=11, color=INK, weight="bold")
        _card(info, .52, rows.iloc[0], TEAL)
        _card(info, .025, rows.iloc[1], BRICK)
        footer(fig, [
            f"Game {int(a.game_id)} · selected within-player contrast; identical axes and snap-relative origin, not a field or LOS reconstruction.",
            "Movement bins are relative to actual NFL alignment. P90 is the 90th percentile of absolute lateral velocity.",
            "Pressure is attributed to this blocker, not a team-play success label. Different play contexts; no technique, assignment or causal inference.",
        ])
        return fig


def plot_f02(table, population):
    matrix = table.pivot(index="depth_group", columns="lateral_group",
                         values="standardized_pressure_pct").reindex(index=PROFILE_LEVELS, columns=PROFILE_LEVELS)
    counts = table.pivot(index="depth_group", columns="lateral_group",
                         values="opportunities").reindex(index=PROFILE_LEVELS, columns=PROFILE_LEVELS)
    low_high, high_low = matrix.loc["Low","High"], matrix.loc["High","Low"]
    spread = high_low-low_high
    n, p = int(table.opportunities.sum()), int(table.pressures.sum())
    with publication_context():
        fig = plt.figure(figsize=(11.4, 6.25))
        heading(fig, "F02  /  NFL EFFECTIVENESS", "Pressure varies with depth and lateral mobility",
                f"{n:,} eligible first-second, pre-pressure opportunities  |  {population['players']} linemen  |  "
                f"{population['games']} games  |  {population['first_season']}–{population['last_season']} seasons")
        ax = fig.add_axes([.15, .185, .47, .525])
        norm = Normalize(vmin=0, vmax=max(15, np.ceil(matrix.to_numpy().max()/5)*5))
        cmap = pressure_cmap()
        im = ax.imshow(matrix.to_numpy(), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(3), ["Low", "Middle", "High"], fontsize=11)
        ax.set_yticks(range(3), ["Low", "Middle", "High"], fontsize=11)
        ax.tick_params(length=0, pad=8, labelcolor=INK)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Lateral velocity P90 (position-relative)", labelpad=11, weight="bold")
        ax.set_ylabel("Retreat depth (position-relative)", labelpad=12, weight="bold")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5,3,1), minor=True)
        ax.set_yticks(np.arange(-.5,3,1), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color=PAPER, linewidth=3)
        for i, d in enumerate(PROFILE_LEVELS):
            for j, l in enumerate(PROFILE_LEVELS):
                rate, count = matrix.loc[d,l], counts.loc[d,l]
                r,g,b,_ = cmap(norm(rate))
                # Contrast-aware labels, direct value plus actual observed support.
                luminance = .2126*r+.7152*g+.0722*b
                color = PAPER if luminance < .51 else INK
                ax.text(j, i-.12, f"{rate:.2f}%", ha="center", va="center", fontsize=20,
                        fontweight="bold", color=color)
                ax.text(j, i+.19, f"n = {count:,}", ha="center", va="center", fontsize=10, color=color)
        # Outlines identify the exact two cited cells; the sequential fill encodes rate.
        for i,j,c in [(0,2,TEAL),(2,0,INK)]:
            ax.add_patch(Rectangle((j-.475,i-.475), .95,.95, fill=False, lw=2.5, ec=c))
        detail = fig.add_axes([.68,.185,.265,.525])
        detail.set_axis_off()
        detail.text(.01,.95,"STANDARDIZED PRESSURE", fontsize=10, weight="bold", color=MUTED, va="top")
        detail.text(.01,.85,f"{spread:.2f} pp", fontsize=33, weight="bold", color=INK, va="top")
        detail.text(.01,.69,"Difference between two\ncontrasting movement profiles", fontsize=11, va="top", linespacing=1.35)
        detail.text(.01,.48,f"{low_high:.2f}%", color=TEAL, fontsize=20, weight="bold", va="top")
        detail.text(.01,.39,"Low depth / high lateral", fontsize=10, va="top")
        detail.text(.01,.28,f"{high_low:.2f}%", color=BRICK, fontsize=20, weight="bold", va="top")
        detail.text(.01,.19,"High depth / low lateral", fontsize=10, va="top")
        detail.text(.01,.045,f"Overall observed pressure: {100*p/n:.2f}%", fontsize=9.5, color=MUTED, va="top")
        footer(fig, [
            "Model-estimated pressure percentages standardized over the observed mix of actual alignment, formation and season; cell n = observed opportunities.",
            "Relative groups use lowest quintile, middle three quintiles and highest quintile within actual C/G/T alignment. These are observational point estimates;",
            "no cell-level uncertainty intervals were exported by the original model. Movement is not a deterministic rule and the estimates are not causal.",
        ])
        return fig
