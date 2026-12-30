"""Recheck approved window evidence and positional-demand summary anchors."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from src.analysis.window_sensitivity_v3 import replay_windows, compare_approved
from src.analysis.publication_robustness import extract_context
from src.analysis import positional_demand as pdemand

output, data, reference = map(Path, sys.argv[1:])
features = pd.read_csv(output / "features/nfl/nfl_movement_opportunity_features.csv", low_memory=False)
cells = pd.read_csv(reference / "window_cells.csv")
primary_ref = cells[cells.model.eq("1s full | frozen primary")].copy().rename(columns={
    "opportunities": "observed_opportunities",
    "pressures": "observed_pressures",
    "players": "observed_players",
})
primary_ref["model"] = "Joint interaction"
primary_ref["position"] = "All"
tables = replay_windows(features, primary_ref, pd.read_csv(reference / "window_contrasts.csv"))
compare_approved(tables, reference)

primary = pdemand.check_population(features)
d = pdemand.add_context(extract_context(data / "player_play.csv", primary))
_, dist = pdemand.distribution_tables(d)
summary = dist.loc[dist.slice_type.eq("all") & dist.weighting.eq("player_balanced")].set_index(["position", "metric"])
expected = {"C": (11, 6213, 1.04, .93), "G": (41, 21511, .82, .90), "T": (31, 19863, 1.25, .91)}
for pos, (players, opportunities, depth, lateral) in expected.items():
    for metric, value in [(pdemand.DEPTH, depth), (pdemand.LATERAL, lateral)]:
        row = summary.loc[(pos, metric)]
        assert int(row.players) == players and int(row.opportunities) == opportunities
        assert np.isclose(row["median"], value, rtol=0, atol=.00501)
contrasts = pdemand.primary_contrasts(d).set_index(["position_a", "position_b", "metric"])
depth_refs = {("C", "G"): (-.22, -.47, .04), ("C", "T"): (.21, .03, .55), ("G", "T"): (.43, .33, .61)}
for pair, expect in depth_refs.items():
    row = contrasts.loc[(*pair, pdemand.DEPTH)]
    assert np.allclose(row[["player_balanced_median_b_minus_a", "ci_lower", "ci_upper"]].astype(float), expect, rtol=0, atol=.00501)
    lateral = contrasts.loc[(*pair, pdemand.LATERAL)]
    assert lateral.ci_lower <= 0 <= lateral.ci_upper
    assert int(row.valid_replicates) == int(lateral.valid_replicates) == 1000
overlap, _ = pdemand.joint_overlap(d)
overlap = overlap.loc[overlap.grid_bin_width.eq(.5) & overlap.weighting.eq("player_balanced")].set_index(["position_a", "position_b"])
for pair, value in {("C", "G"): .669, ("C", "T"): .701, ("G", "T"): .629}.items():
    assert np.isclose(overlap.loc[pair, "overlap_fraction"], value, rtol=0, atol=.00051)
print("PASS: all supporting evidence checks.")
