"""F03–F04: observed Combine measurement windows and linked NFL translation."""
import numpy as np
import pandas as pd

from config import SITUATIONAL_RELATIONSHIPS, TRANSLATION_COUNT_ANCHORS
from src.data_validation import require_unique_keys
from src.features.combine.pass_rush_drop import interpolate_observation
from src.features.combine.passpro_mirror import extract_mirror_phase_features
from src.visualization.style import (
    plt, INK, MUTED, GRID, PAPER, PANEL, TEAL, SLATE, BLUE, GOLD,
    publication_context, heading, footer, clean_axes,
)

F03 = "F03_combine_measurements"
F04 = "F04_movement_translation"
DOMAIN_LABELS = {
    1: "Drop: 1s depth\nNFL: 1s depth",
    2: "Mirror: 1s path distance\nNFL: 1s path distance",
    3: "Mirror phase: lateral P90\nNFL: 1s lateral P90",
    4: "Mirror phase: longitudinal SD\nNFL: 2s longitudinal SD",
    5: "Mirror phase: axis travel ratio\nNFL: 2s axis travel ratio",
}


def _near(a,b,label):
    if not np.isclose(a,b,atol=1e-7,rtol=1e-7):
        raise ValueError(f"{label} does not match the audited measurement: {a} vs {b}")


def build_f03_data(tables, identity):
    """Select exact approved recordings; verify measurement support and values."""
    pid, ids = identity["nfl_id"], identity["recording_ids"]
    frames, metrics = [], []
    for drill, expected_ids in ids.items():
        f = tables[f"case_{drill}_frames.csv"]
        r = tables[f"case_{drill}_recording_features.csv"]
        r = r.loc[r.nfl_id.eq(pid)].copy()
        f = f.loc[f.nfl_id.eq(pid)].copy()
        if set(f.recording_id)!=set(expected_ids) or set(r.recording_id)!=set(expected_ids):
            raise ValueError(f"F03 recording identities changed: {drill}")
        require_unique_keys(r,["recording_id"],f"F03 {drill} records")
        require_unique_keys(f,["recording_id","frame_idx"],f"F03 {drill} frames")
        for rec in r.to_dict("records"):
            rid = rec["recording_id"]
            g = f.loc[f.recording_id.eq(rid)].sort_values("frame_idx").copy()
            common = {"nfl_id":pid,"recording_id":rid,"drill":drill,
                      "attempt":int(g.attempt.iloc[0]),"display_name":g.display_name.iloc[0],
                      "draft_year":int(rec["draft_year"])}
            if drill == "drop":
                if not rec["onset_1p0s_valid"]:
                    raise ValueError("F03 selected Drop window is invalid.")
                onset=float(rec["onset_s"])
                end=onset+1.
                # Use existing interpolation only at the audited bounded endpoint.
                depth=interpolate_observation(g,end,"depth_onset")
                lateral=interpolate_observation(g,end,"lateral_onset")
                _near(depth,rec["onset_1p0s_depth_gain"],"Drop endpoint depth")
                px=g.loc[(g.onset_elapsed_s.gt(1e-8) & g.onset_elapsed_s.lt(1-1e-8))].copy()
                origin={"time_s":0.,"lateral_yd":0.,"longitudinal_yd":0.,"signal":0.}
                endrow={"time_s":1.,"lateral_yd":lateral,"longitudinal_yd":depth,"signal":depth}
                p=pd.concat([pd.DataFrame([origin]),pd.DataFrame({"time_s":px.onset_elapsed_s,
                     "lateral_yd":px.lateral_onset,"longitudinal_yd":px.depth_onset,
                     "signal":px.depth_onset}),pd.DataFrame([endrow])],ignore_index=True)
                metrics.append({**common,"metric":"first_second_depth_gain","value":depth,
                                "unit":"yd","support":1,"start_s":onset,"stop_s":end,
                                "support_type":"recording","sensitivity_flag":bool(rec["sensitivity_flag"])})
            else:
                phase="multidirectional" if drill=="wave" else "lateral_mirror"
                g=g.loc[g.movement_phase.eq(phase)].copy()
                if len(g)<2 or not rec["valid_segmentation"]:
                    raise ValueError(f"F03 invalid phase: {drill}")
                start=float(rec["movement_onset_s"])
                stop=float(tables[f"case_{drill}_segments.csv"].set_index("recording_id").loc[rid,
                         "sprint_start_s" if drill=="wave" else "terminal_start_s"])
                p=pd.DataFrame({"time_s":g.elapsed_s-start,
                                "lateral_yd":g.y-g.y.iloc[0],"longitudinal_yd":g.x-g.x.iloc[0]})
                if drill=="wave":
                    p["signal"]=g.vy_coord_smooth
                    e=tables["case_wave_reversal_events.csv"]
                    e=e.loc[e.recording_id.eq(rid)&e.axis.eq("lateral")].copy()
                    if len(e)!=rec["lateral_event_count"] or len(e)==0:
                        raise ValueError("F03 Wave reversal support differs.")
                    for metric in ("braking_rate","reacceleration_rate"):
                        val=e[metric].median()
                        _near(val,rec[f"lateral_{metric}_median"],f"Wave {metric}")
                        metrics.append({**common,"metric":metric,"value":val,
                                     "unit":"yd/s²","support":int(e[metric].notna().sum()),
                                     "start_s":start,"stop_s":stop,"support_type":"lateral events",
                                     "sensitivity_flag":bool(rec["onset_sensitive_flag"])})
                else:
                    # Original mirror feature excludes the first phase interval.
                    stats=extract_mirror_phase_features(g,rec["mirror_duration_s"])
                    val=stats["mirror_lateral_p90_abs_velocity"]
                    _near(val,rec["mirror_lateral_p90_abs_velocity"],"Mirror lateral P90")
                    valid=g.valid_motion_interval.fillna(False).to_numpy(dtype=bool, copy=True)
                    valid[0]=False
                    p["signal"]=g.vy_coord.abs().where(valid)
                    metrics.append({**common,"metric":"mirror_lateral_p90","value":val,
                                 "unit":"yd/s","support":int(valid.sum()),"start_s":start,"stop_s":stop,
                                 "support_type":"valid motion intervals",
                                 "sensitivity_flag":bool(rec["onset_sensitive_flag"] or rec["terminal_sensitive_flag"])})
            if p[["time_s","lateral_yd","longitudinal_yd"]].isna().any(axis=None):
                raise ValueError(f"F03 path contains missing observations: {drill}")
            frames.append(p.assign(**common))
    points=pd.concat(frames,ignore_index=True)
    summary=pd.DataFrame(metrics)
    events=tables["case_wave_reversal_events.csv"]
    events=events.loc[events.recording_id.isin(ids["wave"])&events.axis.eq("lateral")].copy()
    start=summary.loc[summary.drill.eq("wave"),"start_s"].iloc[0]
    events["phase_time_s"]=events.transition_time_s-start
    return points,summary,events


def build_f04_data(adjusted,mapping):
    """Retain exactly the prespecified primary mappings and pointwise intervals."""
    primary=adjusted.loc[adjusted.priority.eq("primary")].copy()
    require_unique_keys(primary,["relationship_id"],"F04 relationships")
    expected=[r for r in SITUATIONAL_RELATIONSHIPS if r["priority"]=="primary"]
    if set(primary.relationship_id)!=set(r["relationship_id"] for r in expected):
        raise ValueError("F04 primary relationships differ from configured mappings.")
    primary=primary.sort_values("relationship_id")
    for r in expected:
        row=primary.loc[primary.relationship_id.eq(r["relationship_id"])].iloc[0]
        for field in ["combine_feature","nfl_feature"]:
            if row[field]!=r[field]:
                raise ValueError("F04 primary feature mapping changed.")
        match=mapping.loc[mapping.combine_feature.eq(r["combine_feature"])&
                          mapping.nfl_feature.eq(r["nfl_feature"])&
                          mapping.analysis_priority.eq("primary")]
        if len(match)!=1:
            raise ValueError("F04 primary mapping missing or duplicated.")
    if not (primary.ci_lower.le(primary.fully_adjusted_rho)&
            primary.ci_upper.ge(primary.fully_adjusted_rho)&
            primary.ci_lower.ge(-1)&primary.ci_upper.le(1)).all():
        raise ValueError("Invalid primary translation interval.")
    exclude=(primary.ci_lower.gt(0)|primary.ci_upper.lt(0))
    if not exclude.eq(primary.ci_excludes_zero).all():
        raise ValueError("F04 zero-exclusion flag inconsistent.")
    if int(exclude.sum())!=TRANSLATION_COUNT_ANCHORS["primary_adjusted_ci_excluding_zero"]:
        raise ValueError("F04 original primary interval count differs.")
    return primary.assign(plot_label=primary.relationship_id.map(DOMAIN_LABELS))


def build_translation_case(pair,distributions,summary,drop_records,alignment):
    """Descriptive selected pair, with full NFL support and observed Drop attempts."""
    cid=pair["candidate_id"]
    d=distributions.loc[distributions.candidate_id.eq(cid)].copy()
    s=summary.loc[summary.candidate_id.eq(cid)].copy()
    if set(s.side)!={"a","b"} or len(s)!=2:
        raise ValueError("F04 translation case summary incomplete.")
    rows,attempts=[],[]
    for side in ("a","b"):
        pid=int(pair[f"{side}_nfl_id"])
        n=d.loc[d.side.eq(side)&d.nfl_id.eq(pid)]
        p=s.loc[s.side.eq(side)&s.nfl_id.eq(pid)].iloc[0]
        require_unique_keys(n,["game_id","play_id","nfl_id"],"F04 NFL distribution")
        if not n.feature.eq(pair["y_feature"]).all() or len(n)!=p.n or len(n)!=pair[f"{side}_nfl_feature_valid_n"]:
            raise ValueError("F04 selected NFL distribution support differs.")
        for v,q in (("median",.5),("q25",.25),("q75",.75)):
            _near(n.value.quantile(q),p[v],f"F04 {v}")
        _near(p["median"],pair[f"{side}_y_value"],"F04 NFL candidate median")
        r=drop_records.loc[drop_records.nfl_id.eq(pid)].copy()
        valid=r.loc[r.onset_1p0s_valid.eq(True)]
        if len(r)!=int(pair[f"{side}_drop_n_recordings"]) or len(valid)!=int(pair[f"{side}_drop_onset_1p0s_depth_gain__n_valid"]):
            raise ValueError("F04 Drop attempt support differs.")
        _near(valid.onset_1p0s_depth_gain.median(),pair[f"{side}_x_value"],"F04 Combine median")
        pos=alignment.loc[alignment.nfl_id.eq(pid)]
        if pos.opportunities.sum()!=len(n):
            raise ValueError("F04 actual NFL alignment support differs.")
        rows.append({"candidate_id":cid,"side":side,"nfl_id":pid,"display_name":p.display_name,
                     "combine_median":valid.onset_1p0s_depth_gain.median(),"combine_valid_attempts":len(valid),
                     "nfl_median":p["median"],"nfl_q25":p.q25,"nfl_q75":p.q75,"nfl_n":int(p.n),
                     "actual_t_share_pct":100*pos.loc[pos.lined_up_position.eq("T"),"opportunities"].sum()/len(n)})
        attempts.append(valid[["nfl_id","recording_id","onset_1p0s_depth_gain","sensitivity_flag"]].assign(side=side))
    return pd.DataFrame(rows),pd.concat(attempts,ignore_index=True),d


def plot_f03(points,metrics,events,coverage):
    name=points.display_name.iloc[0]
    counts=coverage.set_index("source_drill").features
    with publication_context():
        fig=plt.figure(figsize=(11.4,7.9))
        heading(fig,"F03  /  COMBINE MEASUREMENT","Three drills capture different movement characteristics",
                f"{name}  |  {int(points.draft_year.iloc[0])} Combine  |  {int(counts.sum())} tracking features across the three drills in the study")
        names=["Pass Rush Drop","Five-Yard Wave","Pass Protection Mirror"]
        drill_ids=["drop","wave","mirror"]
        xs=[.075,.39,.705]
        for drill,title,x in zip(drill_ids,names,xs):
            g=points.loc[points.drill.eq(drill)]
            m=metrics.loc[metrics.drill.eq(drill)]
            fig.text(x,.79,title,fontsize=12,fontweight="bold",va="top")
            key={"drop":"Pass Rush Drop","wave":"Five-Yard Wave","mirror":"PassPro Mirror"}[drill]
            fig.text(x,.753,f"{int(counts[key])} features · {g.recording_id.nunique()} recording(s) shown",fontsize=9,color=MUTED,va="top")
            ax=fig.add_axes([x,.455,.245,.245])
            v=fig.add_axes([x,.205,.245,.155])
            for a in (ax,v): clean_axes(a)
            for j,(rid,s) in enumerate(g.groupby("recording_id",sort=True)):
                color=[TEAL,SLATE][j%2]
                ax.plot(s.lateral_yd,s.longitudinal_yd,color=color,lw=2,alpha=.95)
                ax.scatter(s.lateral_yd.iloc[0],s.longitudinal_yd.iloc[0],s=25,facecolor=PAPER,edgecolor=color,zorder=4)
                ax.scatter(s.lateral_yd.iloc[-1],s.longitudinal_yd.iloc[-1],s=25,marker="s",color=color,zorder=4)
                v.plot(s.time_s,s.signal,color=color,lw=1.8,
                       label=f"Attempt {int(s.attempt.iloc[0])}" if drill=="drop" else None)
            ax.set_aspect("equal",adjustable="datalim")
            # Limit tick density, retain physical scale within each panel.
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel("Lateral (yd)",fontsize=9,labelpad=3)
            ax.set_ylabel("Depth (yd)" if drill=="drop" else "Longitudinal (yd)",fontsize=9,labelpad=4)
            ax.set_title({"drop":"Onset → 1s","wave":"Multidirectional phase","mirror":"Mirror phase"}[drill],fontsize=10,pad=6)
            v.set_xlabel("Seconds from estimated onset",fontsize=8.8,labelpad=2)
            v.set_ylabel({"drop":"Depth (yd)","wave":"Smooth lateral vel. (yd/s)","mirror":"Abs. lateral vel. (yd/s)"}[drill],fontsize=8.7,labelpad=3)
            v.xaxis.set_major_locator(MaxNLocator(5));v.yaxis.set_major_locator(MaxNLocator(4))
            if drill=="drop":
                v.set_xlim(0,1);v.legend(frameon=False,fontsize=8,loc="upper left")
                vals=m.sort_values("attempt").value.to_numpy()
                metric=f"{vals[0]:.2f} / {vals[1]:.2f} yd"
                note="1s depth · both recorded attempts"
            elif drill=="wave":
                v.axhline(0,color=MUTED,lw=.65)
                e=events.sort_values("phase_time_s")
                for t in e.phase_time_s:v.axvline(t,color=GOLD,lw=.9,ls="--")
                b=m.loc[m.metric.eq("braking_rate"),"value"].iloc[0]
                r=m.loc[m.metric.eq("reacceleration_rate"),"value"].iloc[0]
                metric=f"{b:.2f} / {r:.2f} yd/s²"
                note=f"Median braking / reaccel · {len(e)} reversals"
            else:
                val=m.value.iloc[0];v.axhline(val,color=GOLD,lw=1.1,ls="--")
                metric=f"{val:.2f} yd/s"
                note="90th percentile · mirror phase"
            fig.text(x,.143,metric,fontsize=16,fontweight="bold",color=TEAL,va="top")
            fig.text(x,.111,note,fontsize=8.7,color=MUTED,va="top")
        footer(fig,["Tracking paths within selected windows; hollow circle = start, square = end. Spatial scales differ by drill; equal aspect within each path.",
                    "Wave dashed lines mark detected lateral reversals; Mirror dashed line marks absolute lateral velocity P90. Drop endpoint uses original bounded interpolation.",
                    "Estimated movement onset and phase boundaries are not cue timestamps. Tracks do not directly measure foot placement, contact force or technique."])
        return fig


def plot_f04(primary,case,attempts):
    with publication_context():
        fig=plt.figure(figsize=(11.4,7.6))
        n=len(primary);excl=int(primary.ci_excludes_zero.sum())
        heading(fig,"F04  /  COMBINE → NFL TRANSLATION","Direct movement translation remains uncertain",
                f"{n} primary player-level comparisons  |  Adjusted for draft class and pre-draft IOL/T  |  95% pointwise player-bootstrap intervals")
        ax=fig.add_axes([.30,.45,.40,.33])
        y=np.arange(n)[::-1]
        ax.axvline(0,color=MUTED,lw=1.15,ls="--")
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID,lw=.65)
        ax.set_yticks(y,[])
        ax.tick_params(length=0,pad=5)
        limit=max(.5,np.ceil(10*max(primary.ci_lower.abs().max(),primary.ci_upper.abs().max()))/10)
        ax.set_xlim(-limit,limit);ax.set_ylim(-.55,n-.45)
        ax.set_xlabel("Adjusted Spearman correlation (ρ)",labelpad=6)
        for i,(r,yy) in enumerate(zip(primary.itertuples(index=False),y)):
            color=TEAL if i==0 else SLATE
            ax.errorbar(r.fully_adjusted_rho,yy,xerr=[[r.fully_adjusted_rho-r.ci_lower],[r.ci_upper-r.fully_adjusted_rho]],
                        fmt="o",ms=7,color=color,capsize=4,lw=2,zorder=3)
            yfig=fig.transFigure.inverted().transform(ax.transData.transform((0,yy)))[1]
            fig.text(.06,yfig,r.plot_label,fontsize=10,va="center",color=INK)
            fig.text(.725,yfig,f"{r.fully_adjusted_rho:+.3f}  [{r.ci_lower:+.3f}, {r.ci_upper:+.3f}]",
                     fontsize=9.4,va="center",color=color,weight="bold" if i==0 else "normal")
            fig.text(.963,yfig,f"n={int(r.players)}",fontsize=9,va="center",ha="right",color=MUTED)
        fig.text(.06,.80,"COMBINE MEASURE / NFL MEASURE",fontsize=8.8,weight="bold",color=MUTED)
        fig.text(.725,.80,f"{excl}/{n} intervals exclude zero",fontsize=10.5,weight="bold",color=TEAL)
        # Selected descriptive case inset: independent task distributions, not prediction.
        fig.text(.06,.357,"Similar drill depth, different typical NFL depth",fontsize=13,weight="bold")
        fig.text(.06,.321,"2024 tackles · selected illustration; onset-based Combine vs snap-based NFL first second",fontsize=9.4,color=MUTED)
        a1=fig.add_axes([.29,.137,.27,.123]);a2=fig.add_axes([.65,.137,.27,.123])
        colors=[SLATE,TEAL]
        ymax=max(2.,np.ceil(max(case.nfl_q75.max(),attempts.onset_1p0s_depth_gain.max())*2)/2)
        for a in (a1,a2):
            a.set_xlim(0,ymax);a.set_ylim(-.5,1.5);a.set_yticks([])
            a.grid(axis="x",color=GRID,lw=.6);a.tick_params(length=0,pad=4,labelsize=8)
            a.set_xlabel("Depth gain (yd)",fontsize=9,labelpad=2)
            from matplotlib.ticker import MaxNLocator
            a.xaxis.set_major_locator(MaxNLocator(4))
        a1.set_title("Combine · all valid attempts",fontsize=10,pad=7)
        a2.set_title("NFL · median and IQR",fontsize=10,pad=7)
        for i,r in enumerate(case.itertuples(index=False)):
            yy=1-i;c=colors[i]
            vals=attempts.loc[attempts.side.eq(r.side),"onset_1p0s_depth_gain"]
            a1.scatter(vals,np.full(len(vals),yy),s=35,color=c,zorder=4)
            a1.scatter(r.combine_median,yy,marker="D",s=29,facecolor=PAPER,edgecolor=c,zorder=5)
            a2.plot([r.nfl_q25,r.nfl_q75],[yy,yy],color=c,lw=3,solid_capstyle="round")
            a2.scatter(r.nfl_median,yy,marker="D",s=40,color=c,zorder=3)
            yf=fig.transFigure.inverted().transform(a1.transData.transform((0,yy)))[1]
            fig.text(.06,yf,r.display_name,fontsize=10,weight="bold",color=c,va="center")
            fig.text(.57,yf,f"{r.combine_median:.2f}\n{r.combine_valid_attempts} rep(s)",fontsize=8.5,color=c,va="center")
            fig.text(.925,yf,f"{r.nfl_median:.2f}\nn={r.nfl_n}",fontsize=8.5,color=c,va="center")
        footer(fig,["NFL targets are player-level medians; adjustment is rank-based. SD = standard deviation. Longitudinal/lateral travel is a unitless ratio.",
                    "Pointwise intervals are not simultaneous. Case: points = drill reps, diamonds = medians, NFL whiskers = middle 50%; descriptive, not predictive."])
        return fig
