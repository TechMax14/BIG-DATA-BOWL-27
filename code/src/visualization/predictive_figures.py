"""F05: selected exploratory associations and retrospective held-out prediction."""
import numpy as np
import pandas as pd

from config import (DIRECT_PRIMARY_TARGETS, PREDICTIVE_MAE_ANCHORS,
                    PREDICTIVE_PAIRED_ROUNDED_ANCHORS, PREDICTIVE_ROBUSTNESS_ROUNDED_ANCHORS)
from src.data_validation import require_unique_keys
from src.visualization.style import (plt, INK, MUTED, GRID, PAPER, PANEL, TEAL, BRICK, SLATE,
                                    publication_context, heading, footer, clean_axes)

F05="F05_incremental_tracking_value"
MPB, POE = DIRECT_PRIMARY_TARGETS
SELECTED_FEATURES={
    "wave_longitudinal_reacceleration_rate_median":"Wave: longitudinal reacceleration",
    "mirror_onset_1p0s_path_distance":"Mirror: first-second path distance",
}
MODEL_IDS=["M0","M1","M2","M3","M4","M5"]
MODEL_LABELS={"M0":"Training-set mean","M1":"Physical profile","M2":"Conventional Combine",
              "M3":"Physical + tracking","M4":"Conventional + tracking","M5":"Position-aware combined"}


def near(a,b,label):
    if not np.allclose(a,b,rtol=1e-7,atol=1e-8):
        raise ValueError(f"F05 {label} differs from verified evidence.")


def build_f05_data(associations,robustness,oof,overall,classes,paired,errors,repeated,repeat_performance,sensitivity):
    """Validate plotted values against complete source tables, not chosen cases."""
    a=associations.loc[associations.target_family.eq("Primary")&
        ((associations.population.eq("All")&associations.model.eq("Year + Combine position adjusted"))|
         (associations.population.isin(["IOL","T"])&associations.model.eq("Draft year adjusted")))].copy()
    keys=["population","drill","feature","target"]
    require_unique_keys(a,keys,"F05 adjusted primary associations")
    require_unique_keys(robustness,keys,"F05 association robustness")
    if len(a)!=192 or len(robustness)!=192 or a.fdr_significant.any() or not a.groupby("population").size().eq(64).all():
        raise ValueError("F05 original 192 primary comparisons differ.")
    ar=a.merge(robustness,on=keys,validate="one_to_one",suffixes=("","_robust"))
    if len(ar)!=192:
        raise ValueError("F05 unmatched primary comparison.")
    near(ar.players,ar.players_robust,"association support")
    near(ar.rho,ar.rho_robust,"association rho")
    sel=ar.loc[ar.population.eq("All")&ar.target.eq(POE)&ar.feature.isin(SELECTED_FEATURES)].copy()
    if len(sel)!=2 or not sel.stable_exploratory_candidate.all() or not sel.ci_excludes_zero.all():
        raise ValueError("F05 approved exploratory examples differ.")
    if not (sel.ci_lower.le(sel.rho)&sel.ci_upper.ge(sel.rho)&sel.ci_lower.ge(-1)&sel.ci_upper.le(1)).all():
        raise ValueError("F05 invalid association intervals.")
    sel=sel.assign(label=sel.feature.map(SELECTED_FEATURES)).sort_values("rho")

    # Check that 66 held-out players have six models for each of two targets.
    require_unique_keys(oof,["nfl_id","target","model_id"],"F05 held-out predictions")
    if len(oof)!=792 or oof.nfl_id.nunique()!=66 or set(oof.model_id)!=set(MODEL_IDS) or set(oof.target)!={MPB,POE}:
        raise ValueError("F05 original prediction cohort differs.")
    if not oof.groupby(["nfl_id","target"]).size().eq(6).all() or not oof.draft_year.eq(oof.held_out_draft_class).all():
        raise ValueError("F05 prediction fold coverage differs.")
    if not oof.groupby(["nfl_id","target"])["observed"].nunique().eq(1).all():
        raise ValueError("F05 models have different held-out observed targets.")
    near(oof.absolute_error,(oof.observed-oof.predicted).abs(),"absolute prediction errors")
    require_unique_keys(overall,["target","model_id"],"F05 pooled performance")
    require_unique_keys(classes,["target","model_id","held_out_draft_class"],"F05 class performance")
    for table,group_keys in [(overall,["target","model_id"]),(classes,["target","model_id","held_out_draft_class"])]:
        calc=oof.groupby(group_keys).absolute_error.agg(mae_replay="mean",players_replay="size").reset_index()
        c=table.merge(calc,on=group_keys,validate="one_to_one")
        if len(c)!=len(calc) or len(c)!=len(table):
            raise ValueError("F05 performance keys differ.")
        near(c.mae,c.mae_replay,"performance MAE");near(c.players,c.players_replay,"performance support")
    primary=paired.loc[paired.comparison.eq("M2_vs_M4")].copy()
    require_unique_keys(primary,["target"],"F05 paired summary")
    if set(primary.target)!={MPB,POE} or not primary.players.eq(66).all():
        raise ValueError("F05 paired cohort differs.")
    e=errors.loc[errors.comparison.eq("M2_vs_M4")].copy()
    require_unique_keys(e,["nfl_id","target"],"F05 paired errors")
    calc=oof.loc[oof.model_id.isin(["M2","M4"])].pivot(index=["nfl_id","target"],columns="model_id",values="absolute_error").reset_index()
    merged=e.merge(calc,on=["nfl_id","target"],validate="one_to_one")
    if len(merged)!=132 or len(e)!=132:
        raise ValueError("F05 paired player error coverage differs.")
    near(merged.reference_error,merged.M2,"M2 error");near(merged.comparison_error,merged.M4,"M4 error")
    near(merged.error_improvement,merged.M2-merged.M4,"paired improvement")
    ix=primary.set_index("target")
    pm=overall.set_index(["target","model_id"])
    for short,target in [("poe",POE),("mpb",MPB)]:
        r=ix.loc[target]; m=merged.loc[merged.target.eq(target)]
        for model,col in [("M2","reference_mae"),("M4","comparison_mae")]:
            near(r[col],pm.loc[(target,model),"mae"],col)
            if round(r[col],3)!=PREDICTIVE_MAE_ANCHORS[f"{short}_{model.lower()}_mae"]:
                raise ValueError("F05 MAE anchor differs.")
        near(r.mean_improvement_pp,m.error_improvement.mean(),"paired mean")
        near(r.relative_improvement_pct,100*r.mean_improvement_pp/r.reference_mae,"relative improvement")
        if not r.bootstrap_ci_lower<=r.mean_improvement_pp<=r.bootstrap_ci_upper or bool(r.interval_excludes_zero)!=(r.bootstrap_ci_lower>0 or r.bootstrap_ci_upper<0):
            raise ValueError("F05 paired bootstrap interval invalid.")
        for bound in ("lower","upper"):
            if round(r[f"bootstrap_ci_{bound}"],3)!=PREDICTIVE_PAIRED_ROUNDED_ANCHORS[f"{short}_ci_{bound}_pp"]:
                raise ValueError("F05 conditional bootstrap anchor differs.")
    deltas=classes.loc[classes.target.eq(POE)&classes.model_id.isin(["M2","M4"])].pivot(
        index="held_out_draft_class",columns="model_id",values=["mae","players"])
    if list(deltas.index)!=[2023,2024,2025] or not deltas[("players","M2")].eq(deltas[("players","M4")]).all():
        raise ValueError("F05 class comparison support differs.")
    dc=pd.DataFrame({"draft_class":deltas.index,"players":deltas[("players","M2")].to_numpy(),
                     "m2_mae":deltas[("mae","M2")].to_numpy(),"m4_mae":deltas[("mae","M4")].to_numpy()})
    dc["improvement_pp"]=dc.m2_mae-dc.m4_mae
    near(np.average(dc.improvement_pp,weights=dc.players),ix.loc[POE,"mean_improvement_pp"],"pooled class gain")
    rep=repeated.loc[repeated.comparison.eq("M2_vs_M4")].copy()
    require_unique_keys(rep,["target"],"F05 repeated-CV summary")
    if set(rep.target)!={MPB,POE}:
        raise ValueError("F05 repeated-CV targets differ.")
    rr=repeat_performance.loc[repeat_performance.model_id.isin(["M2","M4"])].pivot(index=["target","repeat"],columns="model_id",values="mae")
    rr["delta"]=rr.M2-rr.M4
    for row in rep.itertuples(index=False):
        g=rr.loc[row.target]
        if len(g)!=row.repeats or len(g)!=10 or int(g.delta.gt(0).sum())!=row.positive_repeats:
            raise ValueError("F05 repeated-CV support differs.")
        near(g.delta.mean(),row.mean_improvement_pp,"repeated mean")
        short="poe" if row.target==POE else "mpb"
        if row.positive_repeats!=PREDICTIVE_ROBUSTNESS_ROUNDED_ANCHORS[f"{short}_positive_repeats"]:
            raise ValueError("F05 repeated-CV anchor differs.")
    sens=sensitivity.loc[sensitivity.comparison.eq("M2_vs_M4")].copy()
    require_unique_keys(sens,["target","validation_strategy"],"F05 sensitivity")
    if len(sens)!=6 or set(sens.validation_strategy)!={"Draft-class holdout","Repeated player CV","Fixed descriptive targets"}:
        raise ValueError("F05 sensitivity rows differ.")
    for target in [MPB,POE]:
        s=sens.loc[sens.target.eq(target)].set_index("validation_strategy")
        near(s.loc["Draft-class holdout","improvement_pp"],ix.loc[target,"mean_improvement_pp"],"holdout sensitivity")
        near(s.loc["Repeated player CV","improvement_pp"],rep.set_index("target").loc[target,"mean_improvement_pp"],"repeated sensitivity")
    perf=overall.loc[overall.target.eq(POE)].copy().sort_values("model_id")
    if round(float(perf.loc[perf.model_id.eq("M0"),"mae"].iloc[0]),3)!=PREDICTIVE_MAE_ANCHORS["poe_m0_mae"]:
        raise ValueError("F05 population baseline anchor differs.")
    if not perf.r2.lt(0).all():
        raise ValueError("F05 negative pooled POE R² anchor differs.")
    return sel,perf,dc,primary,rep,sens


def plot_f05(assoc,perf,classes,paired,repeated):
    p=paired.set_index("target")
    poe=p.loc[POE];mpb=p.loc[MPB]
    rep=repeated.set_index("target").loc[POE]
    with publication_context():
        fig=plt.figure(figsize=(11.4,7.8))
        heading(fig,"F05  /  INCREMENTAL TRACKING VALUE","Tracking adds limited predictive value",
                "66 linemen  |  2023–2025 draft classes  |  Pressure over expected (POE) is the effectiveness target")
        fig.text(.055,.792,"Selected Combine–POE associations",fontsize=13,weight="bold")
        fig.text(.055,.762,"Exploratory; 0/192 primary adjusted comparisons FDR-significant",fontsize=9.2,color=MUTED)
        ax=fig.add_axes([.075,.506,.39,.178])
        ax.set_xlim(-.65,.65);ax.set_ylim(-.55,1.55);ax.set_yticks([])
        ax.grid(axis="x",color=GRID,lw=.6);ax.axvline(0,color=MUTED,ls="--",lw=1)
        ax.tick_params(length=0,pad=4)
        for i,r in enumerate(assoc.itertuples(index=False)):
            y=1-i
            ax.errorbar(r.rho,y,xerr=[[r.rho-r.ci_lower],[r.ci_upper-r.rho]],fmt="o",color=SLATE,lw=2,capsize=4,ms=7)
            yf=fig.transFigure.inverted().transform(ax.transData.transform((0,y)))[1]
            fig.text(.075,yf+.028,r.label,fontsize=10,weight="bold",va="center",bbox=dict(facecolor=PAPER,edgecolor="none",pad=1.0))
            fig.text(.075,yf-.026,f"ρ {r.rho:+.3f}  [{r.ci_lower:+.3f}, {r.ci_upper:+.3f}]   q={r.q_value:.3f}   n={int(r.players)}",
                     fontsize=9,color=MUTED,va="center",bbox=dict(facecolor=PAPER,edgecolor="none",pad=1.0))
        ax.set_xlabel("Adjusted rank correlation (ρ)",fontsize=10,labelpad=3)
        fig.text(.055,.444,"Pointwise 95% player-bootstrap intervals",fontsize=9,color=MUTED)

        fig.text(.51,.792,"Draft-class holdout · POE prediction",fontsize=13,weight="bold")
        fig.text(.51,.762,"Mean absolute error (pp); lower is better",fontsize=9.2,color=MUTED)
        a=fig.add_axes([.70,.475,.20,.25])
        a.set_ylim(-.6,5.6)
        a.set_xlim(2.22,2.39)
        a.set_yticks([])
        a.grid(axis="x",color=GRID,lw=.6)
        a.axvline(perf.loc[perf.model_id.eq("M0"),"mae"].iloc[0],color=MUTED,ls="--",lw=.9)
        a.tick_params(length=0,pad=4)
        for i,r in enumerate(perf.itertuples(index=False)):
            y=5-i;c=TEAL if r.model_id=="M4" else (INK if r.model_id=="M2" else SLATE)
            a.scatter(r.mae,y,s=44,color=c,zorder=3)
            yf=fig.transFigure.inverted().transform(a.transData.transform((0,y)))[1]
            fig.text(.51,yf,f"{r.model_id}  {MODEL_LABELS[r.model_id]}",fontsize=9.0,va="center",color=c,
                     weight="bold" if r.model_id in ("M2","M4") else "normal")
            fig.text(.925,yf,f"{r.mae:.3f}",fontsize=9.7,color=c,va="center",weight="bold" if r.model_id in ("M2","M4") else "normal")
        fig.text(.51,.432,"All six pooled POE R² values are below zero.",fontsize=9,color=MUTED)

        fig.text(.055,.384,"Does tracking improve conventional Combine predictions?",fontsize=14,weight="bold")
        fig.text(.055,.351,"M2 − M4 absolute error · positive values favor adding tracking",fontsize=9.4,color=MUTED)
        b=fig.add_axes([.18,.142,.43,.163])
        b.set_ylim(-.55,3.55);b.set_xlim(-.03,.17);b.set_yticks([])
        b.grid(axis="x",color=GRID,lw=.6);b.axvline(0,color=MUTED,lw=1,ls="--")
        b.tick_params(length=0,pad=4)
        for i,r in enumerate(classes.itertuples(index=False)):
            y=3-i
            b.scatter(r.improvement_pp,y,s=38,color=SLATE,zorder=3)
            yf=fig.transFigure.inverted().transform(b.transData.transform((0,y)))[1]
            fig.text(.055,yf,f"{r.draft_class} (n={int(r.players)})",fontsize=9.5,va="center")
            fig.text(.625,yf,f"{r.improvement_pp:+.3f}",fontsize=9.5,va="center",color=SLATE)
        b.errorbar(poe.mean_improvement_pp,0,xerr=[[poe.mean_improvement_pp-poe.bootstrap_ci_lower],
                   [poe.bootstrap_ci_upper-poe.mean_improvement_pp]],fmt="D",color=TEAL,capsize=4,lw=2.3,ms=7)
        yf=fig.transFigure.inverted().transform(b.transData.transform((0,0)))[1]
        fig.text(.055,yf,"Pooled (n=66)",fontsize=9.5,va="center",weight="bold")
        fig.text(.625,yf,f"{poe.mean_improvement_pp:+.3f}",fontsize=9.6,va="center",weight="bold",color=TEAL)
        b.set_xlabel("POE MAE improvement (pp)",fontsize=10,labelpad=3)

        fig.text(.74,.309,f"{poe.relative_improvement_pct:+.2f}%",fontsize=25,weight="bold",color=TEAL,va="top")
        fig.text(.74,.263,f"POE relative MAE reduction\n95% gain CI: [{poe.bootstrap_ci_lower:+.3f}, {poe.bootstrap_ci_upper:+.3f}] pp",fontsize=9.0,color=MUTED,va="top")
        fig.text(.74,.20,f"{int(rep.positive_repeats)}/{int(rep.repeats)} repeated CV runs improved",fontsize=9.6,weight="bold",va="top")
        fig.text(.74,.171,f"MPB holdout: {-mpb.relative_improvement_pct:.2f}% higher MAE",fontsize=9.2,color=BRICK,va="top")
        footer(fig,["POE = pressure over expected; MPB = movement profile balance. Associations are adjusted for draft year and pre-draft C/G/T; selected examples, not validated discoveries.",
                    "Holdout targets and preprocessing rebuilt within folds. Pooled interval conditions on existing held-out player predictions; no model retraining in bootstrap.",
                    "Three retrospective held-out classes with overlapping training sets; repeated CV is sensitivity, not independent validation. No prospective claim."])
        return fig
