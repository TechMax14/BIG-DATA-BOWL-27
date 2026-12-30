"""Step 11B: descriptive physical-unit movement demands, not technique or outcome models."""
from itertools import combinations
import numpy as np
import pandas as pd

from config import POSITIONAL_DEMAND_CONFIG as CFG, PLAYER_PLAY_KEYS, WINDOW_ANCHORS
from src.analysis.nfl_joint import prepare_primary
from src.data_validation import require_unique_keys

POSITIONS = CFG["positions"]
METRICS = CFG["primary_metrics"] + CFG["secondary_metrics"]
Q = CFG["quantiles"]
QNAMES = ["q10", "q25", "median", "q75", "q90"]
DEPTH, LATERAL = CFG["primary_metrics"]
ENDPOINT = "absolute_lateral_endpoint_yd"


def check_population(features, anchors=WINDOW_ANCHORS):
    """Use exactly the published sample and verify primary anchors; no re-binning."""
    require_unique_keys(features, PLAYER_PLAY_KEYS, "NFL movement cache")
    d = prepare_primary(features)
    checks = dict(opportunities=len(d), pressures=int(d.pressure_flag.sum()),
                  players=d.nfl_id.nunique(), games=d.game_id.nunique())
    for k, v in checks.items():
        if v != anchors[f"primary_1s_{k}"]:
            raise ValueError(f"Primary population differs: {k} = {v}.")
    if set(d.lined_up_position) != set(POSITIONS) or not d.pressure_flag.isin([0, 1]).all():
        raise ValueError("Unexpected position / pressure data.")
    return d


def add_context(primary):
    """Preserve rows, signed depth and selected pre-snap metadata; no outcome-optimized bins."""
    d = primary.copy()
    d[ENDPOINT] = pd.to_numeric(d["nfl_1s_lateral_net_displacement"], errors="raise").abs()
    for m in METRICS:
        d[m] = pd.to_numeric(d[m], errors="raise")
        if not np.isfinite(d[m].to_numpy(float)).all():
            raise ValueError(f"Missing or non-finite primary movement: {m}.")
        if m != DEPTH and d[m].lt(0).any():
            raise ValueError(f"Negative unsigned measure: {m}.")
    # Endpoint offset cannot exceed cumulative path on the lateral axis (allow float tolerance).
    if (d[ENDPOINT] > d["nfl_1s_lateral_travel"] + 1e-6).any():
        raise ValueError("Lateral endpoint exceeds lateral travel.")
    f = d.offense_formation.astype("string").str.strip().str.upper()
    d["formation_group"] = np.where(f.isna() | f.fillna("").isin(["", "UNKNOWN"]), "UNKNOWN",
                                    np.where(f.fillna("").eq("SHOTGUN"), "SHOTGUN", "OTHER_KNOWN"))
    dist = pd.to_numeric(d.yards_to_go, errors="coerce")
    d["distance_group"] = pd.cut(dist.where(dist.ge(0) & np.isfinite(dist)), [-0.00001, 3, 6, 10, np.inf],
                                 labels=CFG["distance_levels"][:-1]).astype("string").fillna("UNKNOWN")
    return d


def support(d):
    return dict(opportunities=len(d), players=d.nfl_id.nunique(), games=d.game_id.nunique())


def is_supported(s, cfg=CFG):
    return all(s[k] >= cfg[f"slice_min_{k}"] for k in ("opportunities", "players", "games"))


def quantiles(values, weights=None, q=Q):
    """Inverse empirical CDF, including for equal weights; no interpolation or smoothing."""
    x = np.asarray(values, dtype=float)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if x.shape != w.shape or not np.isfinite(x).all() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Invalid empirical distribution or weights.")
    if w.sum() <= 0:
        return np.full(len(q), np.nan)
    order = np.argsort(x, kind="stable")
    return sorted_quantiles(x[order], w[order], q)


def sorted_quantiles(x, w, q):
    positive = w > 0
    if not positive.any():
        return np.full(len(q), np.nan)
    x, w = x[positive], w[positive]
    cumulative = np.cumsum(w)
    idx = np.searchsorted(cumulative, np.asarray(q) * cumulative[-1], side="left")
    return x[np.minimum(idx, len(x)-1)]


def weights(d, kind):
    if kind == "opportunity":
        return np.ones(len(d))
    if kind == "player_balanced":
        return 1. / d.groupby("nfl_id")["nfl_id"].transform("size").to_numpy(float)
    raise ValueError(f"Unknown weighting: {kind}")


def iter_slices(d, cfg=CFG):
    """No Cartesian context fishing: formation and distance are separate one-way stratifications."""
    yield "all", "ALL", d
    for field, levels, label in [("formation_group", CFG["formation_levels"], "formation"),
                                 ("distance_group", CFG["distance_levels"], "distance")]:
        for level in levels:
            yield label, level, d.loc[d[field].eq(level)]
    # Descriptive post-snap restriction, not a pre-snap context or isolated 1-on-1 label.
    yield "recorded_rusher_sensitivity", "ONE_RECORDED_RUSHER", d.loc[d.pass_rushers_encountered.eq(1)]
    # Prevent a player's handful of snaps at another alignment from silently
    # dominating the equal-player comparison; preserve the full primary sample.
    by_alignment=d.groupby(["nfl_id","lined_up_position"])
    eligible=(by_alignment.game_id.transform("size").ge(cfg["within_player_min_opportunities"])
              & by_alignment.game_id.transform("nunique").ge(cfg["within_player_min_games"]))
    yield "alignment_support_sensitivity", "SUPPORTED_PLAYER_POSITION", d.loc[eligible]


def distribution_tables(d, cfg=CFG):
    """Every slice × alignment retained, even when empty or sparse."""
    coverage, rows = [], []
    for kind, level, sl in iter_slices(d, cfg):
        for pos in POSITIONS:
            g = sl.loc[sl.lined_up_position.eq(pos)]
            s = support(g)
            identity = dict(slice_type=kind, slice_level=level, position=pos, **s,
                            support_status="ADEQUATE" if is_supported(s, cfg) else ("EMPTY" if not len(g) else "SPARSE"))
            coverage.append(identity)
            for weighting in CFG["weightings"]:
                w = weights(g, weighting)
                for m in METRICS:
                    v = quantiles(g[m], w)
                    rows.append(dict(**identity, weighting=weighting, metric=m,
                                     **dict(zip(QNAMES, v))))
    return pd.DataFrame(coverage), pd.DataFrame(rows)


def window_coverage(features, primary):
    """Retain eligibility context; never redefine the first-second sample."""
    rows = []
    for pos in ["ALL", *POSITIONS]:
        a = features if pos == "ALL" else features.loc[features.lined_up_position.eq(pos)]
        b = primary if pos == "ALL" else primary.loc[primary.lined_up_position.eq(pos)]
        rows.append(dict(position=pos, eligible_opportunities=len(a),
                         valid_1s=int(a.nfl_1s_window_valid.eq(True).sum()),
                         primary_1s=len(b), primary_players=b.nfl_id.nunique(),
                         primary_games=b.game_id.nunique(), primary_pressures=int(b.pressure_flag.sum()),
                         excluded=len(a)-len(b)))
    return pd.DataFrame(rows)


def player_variation(d, cfg=CFG):
    """Within-player summaries at actual alignment; sparse rows visible, not silently excluded."""
    rows, supports = [], []
    for (pid, pos), g in d.groupby(["nfl_id", "lined_up_position"], sort=True):
        s = support(g)
        ok = (s["opportunities"] >= cfg["within_player_min_opportunities"]
              and s["games"] >= cfg["within_player_min_games"])
        identity = dict(nfl_id=pid, position=pos, opportunities=s["opportunities"],
                        games=s["games"], support_status="ADEQUATE" if ok else "SPARSE")
        supports.append(identity)
        for m in METRICS:
            v = quantiles(g[m])
            rows.append(dict(**identity, metric=m, **dict(zip(QNAMES, v)), iqr=v[3]-v[1]))
    player = pd.DataFrame(rows)
    sup = pd.DataFrame(supports)
    sup["observed_positions"] = sup.groupby("nfl_id").position.transform("size")
    totals = []
    for pos in POSITIONS:
        for m in METRICS:
            g = player.loc[player.position.eq(pos) & player.metric.eq(m)]
            eligible = g.loc[g.support_status.eq("ADEQUATE")]
            v = quantiles(eligible.iqr, q=[.25, .5, .75])
            totals.append(dict(position=pos, metric=m, players_observed=len(g), players_supported=len(eligible),
                               median_player_iqr=v[1], q25_player_iqr=v[0], q75_player_iqr=v[2]))
    paired = []
    good = player.loc[player.support_status.eq("ADEQUATE")]
    for a, b in combinations(POSITIONS, 2):
        for m in METRICS:
            p = good.loc[good.metric.eq(m)].pivot(index="nfl_id", columns="position", values="median")
            p = p.reindex(columns=[a,b]).dropna()
            diff = p[b]-p[a]
            v = quantiles(diff, q=[.25,.5,.75])
            paired.append(dict(position_a=a, position_b=b, metric=m, paired_players=len(p),
                               support_status="ADEQUATE" if len(p)>=cfg["paired_min_players"] else "SPARSE",
                               q25_b_minus_a=v[0], median_b_minus_a=v[1], q75_b_minus_a=v[2]))
    return sup, player, pd.DataFrame(totals), pd.DataFrame(paired)


def joint_overlap(d, cfg=CFG):
    """Discrete joint distribution overlap (sum of smaller bin masses), grid-width sensitivity.

    The fixed zero-origin grid is a descriptive summary, not a corridor or a classifier.
    It measures distribution overlap of recorded depth and P90 speed, not physical lane width.
    """
    rows, grid = [], []
    supported = {pos: is_supported(support(d.loc[d.lined_up_position.eq(pos)]), cfg) for pos in POSITIONS}
    for width in cfg["overlap_bin_widths"]:
        for kind in CFG["weightings"]:
            masses = {}
            for pos in POSITIONS:
                g = d.loc[d.lined_up_position.eq(pos)]
                w = weights(g, kind)
                if len(g):
                    bins = pd.DataFrame({"depth_bin":np.floor(g[DEPTH].to_numpy()/width).astype(int),
                                         "speed_bin":np.floor(g[LATERAL].to_numpy()/width).astype(int),
                                         "weight":w})
                    mass = bins.groupby(["depth_bin","speed_bin"]).weight.sum()/w.sum()
                else:
                    mass = pd.Series(dtype=float, index=pd.MultiIndex.from_tuples([],names=["depth_bin","speed_bin"]))
                masses[pos] = mass
                if width == cfg["primary_overlap_bin_width"]:
                    for (db, sb), p in mass.items():
                        grid.append(dict(position=pos, weighting=kind, bin_width=width,
                                         depth_lower_yd=db*width, speed_lower_yd_s=sb*width, mass=p))
            for a,b in combinations(POSITIONS,2):
                u,v=masses[a],masses[b]
                both=pd.concat([u,v],axis=1).fillna(0)
                overlap=float(both.min(axis=1).sum()) if len(u) and len(v) else np.nan
                rows.append(dict(position_a=a,position_b=b,weighting=kind,grid_bin_width=width,
                                 overlap_fraction=overlap,
                                 support_status="ADEQUATE" if supported[a] and supported[b] else "SPARSE"))
    return pd.DataFrame(rows), pd.DataFrame(grid)


def primary_contrasts(d, cfg=CFG):
    """Pointwise crossed player/game multiplier bootstrap for player-balanced medians.

    Sample observed player and game clusters independently with replacement. Their
    multiplicities multiply at intersections; each sampled player's within-position
    empirical distribution is normalized by game-weighted exposure. This preserves
    shared player/game dependence across position comparisons. Conditional descriptive
    intervals, not causal or prospective; no p-values, no context scanning.
    """
    pids, pu = pd.factorize(d.nfl_id, sort=True)
    gids, gu = pd.factorize(d.game_id, sort=True)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    nrep = cfg["bootstrap_replicates"]
    plan = {}
    supports={}
    for pos in POSITIONS:
        ix = np.flatnonzero(d.lined_up_position.to_numpy()==pos)
        g = d.iloc[ix]
        supports[pos]=is_supported(support(g), cfg)
        p,gc=pids[ix],gids[ix]
        ords={}
        for m in CFG["primary_metrics"]:
            x=g[m].to_numpy(float)
            order=np.argsort(x,kind="stable")
            ords[m]=(x[order],order)
        plan[pos]=(p,gc,ords)
    estimates = {(pos,m):quantiles(d.loc[d.lined_up_position.eq(pos),m],
                    weights(d.loc[d.lined_up_position.eq(pos)],"player_balanced"),q=[.5])[0]
                 for pos in POSITIONS for m in CFG["primary_metrics"]}
    simple = {(pos,m):quantiles(d.loc[d.lined_up_position.eq(pos),m],q=[.5])[0]
              for pos in POSITIONS for m in CFG["primary_metrics"]}
    draws = {(pos,m):np.full(nrep,np.nan) for pos in POSITIONS for m in CFG["primary_metrics"]}
    for i in range(nrep):
        pc = rng.multinomial(len(pu),np.full(len(pu),1/len(pu)))
        gc = rng.multinomial(len(gu),np.full(len(gu),1/len(gu)))
        for pos,(p,g,ords) in plan.items():
            if not supports[pos]:
                continue
            gw=gc[g].astype(float)
            total=np.bincount(p,weights=gw,minlength=len(pu))
            w=np.divide(gw*pc[p],total[p],out=np.zeros(len(p)),where=total[p]>0)
            for m,(sorted_x,order) in ords.items():
                draws[pos,m][i]=sorted_quantiles(sorted_x,w[order],[.5])[0]
    rows=[]
    for a,b in combinations(POSITIONS,2):
        for m in CFG["primary_metrics"]:
            delta=draws[b,m]-draws[a,m]
            valid=np.isfinite(delta)
            available = supports[a] and supports[b] and valid.mean()>=cfg["bootstrap_min_valid_fraction"]
            ci=np.quantile(delta[valid],[.025,.975]) if available else [np.nan,np.nan]
            rows.append(dict(position_a=a,position_b=b,metric=m,
                             player_balanced_median_b_minus_a=estimates[b,m]-estimates[a,m],
                             opportunity_median_b_minus_a=simple[b,m]-simple[a,m],
                             ci_lower=ci[0],ci_upper=ci[1],valid_replicates=int(valid.sum()),
                             attempted_replicates=nrep,interval_status="AVAILABLE" if available else "UNAVAILABLE_SUPPORT"))
    return pd.DataFrame(rows)
