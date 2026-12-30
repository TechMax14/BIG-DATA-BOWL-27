"""F06: verified descriptive Combine traits, separated from later NFL outcomes."""
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from config import CASE_STUDY_CONFIG
from src.case_studies.candidate_selection import midpoint_rank
from src.visualization.style import plt, INK, MUTED, GRID, PANEL, SLATE, BLUE, TEAL, PAPER, heading, footer, publication_context

F06="F06_player_movement_profiles"
TRAITS=CASE_STUDY_CONFIG["trait_features"]
LABELS={
    TRAITS[0]:("Drop · early retreat depth","yd","drop","onset_1p0s_depth_gain"),
    TRAITS[1]:("Mirror · lateral velocity P90","yd/s","mirror","mirror_lateral_p90_abs_velocity"),
    TRAITS[2]:("Wave · lateral braking rate","yd/s²","wave","lateral_braking_rate_median"),
    TRAITS[3]:("Wave · lateral reacceleration","yd/s²","wave","lateral_reacceleration_rate_median"),
}
CANDIDATE_ID="TRAIT-2024-IOL-02"
IDS=[57172,57194]
COLORS={IDS[0]:SLATE,IDS[1]:BLUE}


def verify_equal(a,b,what):
    if not np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=1e-6,rtol=1e-7):
        raise ValueError(f"F06 {what} differs from verified source.")


def build_f06_data(pair,profiles,review,reconstructed,inventory,alignment,records,effectiveness):
    """Replay ranks on the complete 08A cohort and metrics from all 08B recordings."""
    if pair.candidate_id!=CANDIDATE_ID or [int(pair.a_nfl_id),int(pair.b_nfl_id)]!=IDS:
        raise ValueError("F06 approved pair differs.")
    if len(profiles)!=66 or profiles.nfl_id.nunique()!=66:
        raise ValueError("F06 original reference cohort differs.")
    ref=profiles.loc[profiles.draft_year.eq(2024)&profiles.combine_position_group.eq("IOL")].copy()
    if len(ref)!=11 or ref.nfl_id.nunique()!=11 or not set(IDS)<=set(ref.nfl_id):
        raise ValueError("F06 reference stratum differs.")
    ref_rows=[]
    for feature in TRAITS:
        ranks=midpoint_rank(ref[feature])
        verify_equal(ranks,ref[feature+"__pctile"],"reference midpoint ranks")
        if not ref[feature+"__reference_n"].eq(11).all() or ref[feature].isna().any():
            raise ValueError("F06 reference metric support differs.")
        for pid,value,rank in zip(ref.nfl_id,ref[feature],ranks):
            ref_rows.append(dict(nfl_id=int(pid),feature=feature,value=value,percentile=100*rank,reference_n=11))
    rp=ref.set_index("nfl_id")
    rv=review.set_index("nfl_id",verify_integrity=True)
    rc=reconstructed.set_index("nfl_id",verify_integrity=True)
    ef=effectiveness.set_index("nfl_id",verify_integrity=True)
    points=[]; attempts=[]; context=[]
    for side,pid in zip(("a","b"),IDS):
        row=rp.loc[pid]; name=row.display_name
        if (row.nfl_position!="C" or name!=pair[f"{side}_display_name"] or rv.loc[pid,"display_name"]!=name
            or rv.loc[pid,"nfl_position"]!="C" or not row.trait_eligible):
            raise ValueError("F06 player identity or eligibility differs.")
        inv=inventory.loc[inventory.nfl_id.eq(pid)]
        if inv.recording_id.duplicated().any() or inv.groupby("drill").size().to_dict()!={"drop":2,"mirror":1,"wave":1}:
            raise ValueError("F06 expected both Drop attempts, one Wave, one Mirror.")
        by_drill={}
        for drill,df in records.items():
            got=df.loc[df.nfl_id.eq(pid)].sort_values("recording_id")
            expect=inv.loc[inv.drill.eq(drill)].sort_values("recording_id")
            if got.recording_id.tolist()!=expect.recording_id.tolist() or got.recording_id.duplicated().any():
                raise ValueError("F06 reconstructed recording coverage changed.")
            by_drill[drill]=got
        if by_drill["drop"].sensitivity_flag.any():
            raise ValueError("F06 selected Drop quality flag changed.")
        if not by_drill["wave"].valid_segmentation.all() or not by_drill["mirror"].valid_segmentation.all():
            raise ValueError("F06 Wave/Mirror segmentation changed.")
        verify_equal(by_drill["wave"].lateral_event_count.iloc[0],row.wave_lateral_event_count,"Wave event support")
        verify_equal(by_drill["mirror"].lateral_reversal_count.iloc[0],row.mirror_n_reversals,"Mirror event support")
        if int(row.quality_flag_count)!=0 or bool(row.wave_lateral_low_event_support) or int(row.wave_lateral_event_count)<2:
            raise ValueError("F06 selected quality support changed.")
        for feature in TRAITS:
            label,unit,drill,raw=LABELS[feature]
            vals=by_drill[drill][raw].to_numpy(dtype=float)
            if len(vals)!=({"drop":2,"mirror":1,"wave":1}[drill]) or not np.isfinite(vals).all():
                raise ValueError("F06 recording metric availability changed.")
            agg=float(np.median(vals))
            verify_equal([agg]*4,[row[feature],rv.loc[pid,feature],rc.loc[pid,feature],pair[f"{side}_{feature}"]],feature)
            verify_equal(100*row[feature+"__pctile"],100*pair[f"{side}_{feature}__pctile"],"pair percentile")
            verify_equal(row[feature+"__reference_n"],pair[f"{side}_{feature}__reference_n"],"pair reference n")
            events=int(row.wave_lateral_event_count) if drill=="wave" else (int(row.mirror_n_reversals) if drill=="mirror" else None)
            points.append(dict(nfl_id=pid,display_name=name,feature=feature,label=label,unit=unit,value=float(row[feature]),
                               percentile=100*row[feature+"__pctile"],reference_n=11,recordings=len(vals),
                               event_count=events,recording_min=float(vals.min()),recording_max=float(vals.max())))
            for rid,val in zip(by_drill[drill].recording_id,vals):
                attempts.append(dict(nfl_id=pid,display_name=name,drill=drill,feature=feature,recording_id=int(rid),value=val,unit=unit))
        a=alignment.loc[alignment.nfl_id.eq(pid)]
        if len(a)!=1 or a.iloc[0].lined_up_position!="C" or not np.isclose(a.iloc[0].opportunity_share_pct,100):
            raise ValueError("F06 actual NFL alignment changed.")
        a=a.iloc[0];e=ef.loc[pid]
        cols=["opportunities","games","pressure_rate_pct","expected_pressure_pct","pressure_over_expected_pp"]
        for c in cols:
            verify_equal([row[c]]*3,[e[c],rv.loc[pid,c],pair[f"{side}_{c}"]],c)
        verify_equal([a.opportunities,a.games],[e.opportunities,e.games],"NFL support")
        verify_equal(100*a.pressures/a.opportunities,e.pressure_rate_pct,"observed pressure")
        verify_equal(e.pressure_rate_pct-e.expected_pressure_pct,e.pressure_over_expected_pp,"POE arithmetic")
        context.append(dict(nfl_id=pid,display_name=name,**{c:e[c] for c in cols},actual_alignment="C",
                            alignment_share_pct=100.,pressures=int(a.pressures),draft_year=2024,pre_draft_position="C"))
    return pd.DataFrame(points),pd.DataFrame(attempts),pd.DataFrame(context),pd.DataFrame(ref_rows)


def plot_f06(points,attempts,context,reference):
    with publication_context():
        fig=plt.figure(figsize=(11.4,7.6))
        heading(fig,"F06  /  DESCRIPTIVE PLAYER PROFILES","Different movement traits, same NFL position",
                "Zach Frazier and Cooper Beebe  |  2024 Combine  |  11 interior OL in the eligible study reference group")
        fig.text(.055,.779,"Combine movement profile",fontsize=13,weight="bold")
        fig.text(.055,.748,"Percentile of measured magnitude, not a performance grade",fontsize=9.4,color=MUTED)
        ax=fig.add_axes([.32,.435,.36,.251])
        ax.set_xlim(-4,104);ax.set_ylim(-.55,3.55);ax.set_yticks([])
        ax.set_xticks([0,25,50,75,100]);ax.grid(axis="x",color=GRID,lw=.7);ax.tick_params(length=0,pad=4)
        ax.spines["left"].set_visible(False)
        fig.text(.73,.709,"Frazier",fontsize=10,weight="bold",color=COLORS[IDS[0]])
        fig.text(.86,.709,"Beebe",fontsize=10,weight="bold",color=COLORS[IDS[1]])
        for i,feature in enumerate(TRAITS):
            y=3-i; subset=points.loc[points.feature.eq(feature)]
            label,unit,*_=LABELS[feature]
            yf=fig.transFigure.inverted().transform(ax.transData.transform((0,y)))[1]
            fig.text(.055,yf+.009,label,fontsize=10.2,weight="bold",va="center")
            fig.text(.055,yf-.013,unit,fontsize=9.1,color=MUTED,va="center")
            for j,pid in enumerate(IDS):
                r=subset.loc[subset.nfl_id.eq(pid)].iloc[0]
                ax.scatter(r.percentile,y+(.12 if j==0 else -.12),s=50,marker=("o" if j==0 else "D"),color=COLORS[pid],zorder=3)
                x=.73 if j==0 else .86
                fig.text(x,yf+.012,f"{r.value:.2f}",fontsize=12,weight="bold",color=COLORS[pid],va="center")
                fig.text(x,yf-.012,f"Pct. {r.percentile:.0f}",fontsize=9,color=MUTED,va="center")
        ax.set_xlabel("Within-class / pre-draft IOL percentile",fontsize=10,labelpad=4)
        ax.scatter([],[],marker="o",color=COLORS[IDS[0]],label="Frazier")
        ax.scatter([],[],marker="D",color=COLORS[IDS[1]],label="Beebe")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,1.18),ncol=2,frameon=False,fontsize=9,handletextpad=.2,columnspacing=1.3)
        # Small repeated-measure notes, explicitly not confidence intervals.
        drops=attempts.loc[attempts.drill.eq("drop")]
        droptext=[" / ".join(f"{v:.2f}" for v in drops.loc[drops.nfl_id.eq(pid),"value"]) for pid in IDS]
        wave=points.loc[points.feature.eq(TRAITS[2])].set_index("nfl_id")
        fig.text(.055,.358,f"Drop attempts (yd), Frazier vs Beebe:  {droptext[0]} vs {droptext[1]}   |   Wave lateral reversals: {int(wave.loc[IDS[0],'event_count'])} vs {int(wave.loc[IDS[1],'event_count'])}",
                 fontsize=9.1,color=MUTED)
        fig.text(.055,.302,"Later NFL pressure over expected (POE) · separate from Combine traits",fontsize=13,weight="bold")
        for j,pid in enumerate(IDS):
            r=context.loc[context.nfl_id.eq(pid)].iloc[0]; x=.055+j*.455
            fig.patches.append(FancyBboxPatch((x,.133),.42,.134,boxstyle="round,pad=0.007,rounding_size=.009",transform=fig.transFigure,facecolor=PANEL,edgecolor="none",zorder=-1))
            fig.text(x+.013,.248,r.display_name,fontsize=11,weight="bold",color=COLORS[pid],va="top")
            fig.text(x+.013,.221,f"{r.pressure_over_expected_pp:+.2f} pp",fontsize=20,weight="bold",color=INK,va="top")
            fig.text(x+.19,.217,f"{r.pressure_rate_pct:.2f}% observed\n{r.expected_pressure_pct:.2f}% expected",fontsize=9.5,color=MUTED,va="top")
            fig.text(x+.013,.155,f"{int(r.opportunities):,} opportunities · {int(r.games)} games · 100% C alignment",fontsize=9.2,color=MUTED,va="center")
        footer(fig,["Combine ranks use midpoint ranks of 11 observed players within the 2024 IOL study cohort; higher magnitude does not imply better play.",
                    "Drop: median of both valid recordings; Wave and Mirror: one recording each. P90 = 90th percentile of absolute lateral velocity. Wave reversal support: 3 vs 2.",
                    "NFL POE = observed minus game-cross-fitted context-expected pressure; negative is below expected. Selected contrast, not a causal or draft prediction."])
        return fig
