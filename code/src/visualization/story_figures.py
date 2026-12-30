"""Football-first alternatives to F02, F06 and F07. No new empirical claims."""
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
from matplotlib.colors import Normalize
from src.visualization.style import (
    plt, INK, MUTED, GRID, PANEL, PAPER, TEAL, BRICK, SLATE, BLUE, GOLD,
    publication_context, pressure_cmap,
)
from src.visualization.trait_figures import IDS, TRAITS
from src.visualization.protocol_figures import GEOMETRIES
from src.analysis.publication_robustness import PRIMARY, EXPANDED, SINGLE

STORY_STYLE = {"version":"football-first-1.0","field":"#214C42","field_line":"#A7C8B5",
               "field_light":"#DDF0E3","gold_light":"#FFCF82","ink":INK,"teal":TEAL,
               "brick":BRICK,"slate":SLATE,"blue":BLUE,"paper":PAPER}
FIELD=STORY_STYLE["field"]
FL=STORY_STYLE["field_line"]
LIGHT=STORY_STYLE["field_light"]
GOLD_LIGHT=STORY_STYLE["gold_light"]
F02="F02_football_movement_pressure"
F06="F06_scouting_comparison"
F07="F07_adaptive_pass_protection_test"

def rect(fig,x,y,w,h,color=PANEL,edge="none",radius=.012,lw=1):
    # Artist is behind figure text and axes.
    fig.patches.append(FancyBboxPatch((x,y),w,h,transform=fig.transFigure,
        boxstyle=f"round,pad=0.002,rounding_size={radius}",facecolor=color,
        edgecolor=edge,linewidth=lw,zorder=-5))

def txt(fig,x,y,s,fs=12,color=INK,weight="normal",ha="left",va="top",**kw):
    fig.text(x,y,s,fontsize=fs,color=color,fontweight=weight,ha=ha,va=va,**kw)

def banner(fig,id,title,subtitle):
    fig.patches.append(Rectangle((0,.815),1,.185,transform=fig.transFigure,facecolor=INK,zorder=-5))
    txt(fig,.045,.96,id,11,LIGHT,"bold")
    txt(fig,.045,.925,title,25,PAPER,"bold")
    txt(fig,.045,.865,subtitle,11.4,LIGHT)

def rule(fig,x1,x2,y,color=GRID):
    from matplotlib.lines import Line2D
    fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,color=color,lw=1,zorder=0))

def field(fig,box,xlim=(0,10),ylim=(0,6),startline=None):
    ax=fig.add_axes(box,facecolor=FIELD)
    ax.set_xlim(*xlim);ax.set_ylim(*ylim);ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    for y in np.linspace(ylim[0],ylim[1],5)[1:-1]:
        ax.axhline(y,color=FL,alpha=.28,lw=.8,zorder=1)
        for x in np.linspace(xlim[0],xlim[1],9)[1:-1]:
            ax.plot([x,x],[y-.08*(ylim[1]-ylim[0])/6,y+.08*(ylim[1]-ylim[0])/6],
                    color=FL,lw=.8,alpha=.65,zorder=1)
    if startline is not None:
        ax.axhline(startline,color=LIGHT,lw=1.45,ls=(0,(4,3)),alpha=.9,zorder=2)
    return ax

def arrow(ax,p,q,color=LIGHT,lw=2.7,rad=0,ls="-",alpha=1):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=15,
        linewidth=lw,color=color,connectionstyle=f"arc3,rad={rad}",
        shrinkA=3,shrinkB=3,linestyle=ls,alpha=alpha,zorder=4))

def token(ax,p,color=PAPER,label="OL",s=240):
    ax.scatter(*p,s=s,c=color,edgecolor=FIELD,lw=1.4,zorder=6)
    ax.text(*p,label,fontsize=7.2,weight="bold",color=FIELD,ha="center",va="center",zorder=7)

def dot_grid(fig,box,rate,color):
    ax=fig.add_axes(box);ax.set_axis_off();ax.set_xlim(-.5,19.5);ax.set_ylim(-.5,4.5)
    i=np.arange(100); n=int(np.floor(rate+.5))
    ax.scatter(i%20,4-i//20,s=15,c=np.where(i<n,color,"#D5DEE0"),linewidths=0)
    return n

def validate_f02(cells,contrasts):
    keys=["depth_group","lateral_group"]
    if len(cells)!=9 or cells.duplicated(keys).any() or set(map(tuple,cells[keys].to_numpy()))!={(d,l) for d in ["Low","Middle","High"] for l in ["Low","Middle","High"]}:
        raise ValueError("Expected the nine original F02 cells.")
    if not cells.standardized_pressure_pct.between(0,100).all() or cells.opportunities.sum()!=47587 or cells.pressures.sum()!=4020:
        raise ValueError("F02 support or probability invalid.")
    if len(contrasts)!=3 or contrasts.model.duplicated().any() or set(contrasts.model)!={PRIMARY,EXPANDED,SINGLE}:
        raise ValueError("Expected three verified 09F contrasts.")
    ix=contrasts.set_index("model").loc[[PRIMARY,EXPANDED,SINGLE]]
    if not ix.interval_status.eq("AVAILABLE").all() or not np.isfinite(ix[["ci_lower_pp","ci_upper_pp","joint_profile_spread_pp"]]).all(axis=None):
        raise ValueError("09F intervals unavailable; review before publication.")
    if not (ix.ci_lower_pp.le(ix.joint_profile_spread_pp)&ix.ci_upper_pp.ge(ix.joint_profile_spread_pp)).all():
        raise ValueError("F02 contrast interval malformed.")
    if not np.allclose(ix.high_depth_low_lateral_pct-ix.low_depth_high_lateral_pct,ix.joint_profile_spread_pp,atol=1e-8):
        raise ValueError("09F contrasts not reproducible.")
    v=cells.set_index(keys).standardized_pressure_pct
    if not np.allclose([v.loc["Low","High"],v.loc["High","Low"]],
            ix.loc[PRIMARY,["low_depth_high_lateral_pct","high_depth_low_lateral_pct"]].to_numpy(float),atol=1e-6):
        raise ValueError("F02 scientific figure does not match 09F.")
    if ix.opportunities.tolist()!=[47587,47587,44258] or ix.players.tolist()!=[66,66,66]:
        raise ValueError("09F denominators changed.")
    return ix.reset_index()

def plot_story_f02(cells,contrasts):
    c=validate_f02(cells,contrasts)
    orig=c.iloc[0]
    with publication_context():
        fig=plt.figure(figsize=(13,9.1))
        banner(fig,"NFL PASS PROTECTION  /  FIRST SECOND",
               "Two movement patterns. Two very different pressure rates.",
               "47,587 eligible opportunities  ·  66 linemen  ·  2023–2025  ·  movement measured before recorded pressure")
        for j,(title,sub,rate,col,endpoint) in enumerate([
            ("Less retreat, faster side-to-side","LOW DEPTH / HIGH LATERAL",orig.low_depth_high_lateral_pct,TEAL,(8.1,2.1)),
            ("More retreat, slower side-to-side","HIGH DEPTH / LOW LATERAL",orig.high_depth_low_lateral_pct,BRICK,(4.9,5.1)),
        ]):
            x=.045+j*.466
            rect(fig,x,.467,.443,.318)
            txt(fig,x+.016,.765,title,14,col,"bold")
            txt(fig,x+.016,.728,sub,9.5,MUTED,"bold")
            ax=field(fig,[x+.017,.567,.194,.141],startline=1.05)
            token(ax,(4.4,1.05));arrow(ax,(4.4,1.05),endpoint,color=PAPER,lw=3.0)
            ax.scatter(*endpoint,s=67,c=col,edgecolor=PAPER,lw=1.5,zorder=5)
            ax.text(.4,5.62,"RETREAT ↑",color=LIGHT,fontsize=7.5,weight="bold",va="top")
            txt(fig,x+.227,.704,f"{rate:.2f}%",34,col,"bold")
            txt(fig,x+.227,.642,"estimated pressure rate",11,INK)
            n=dot_grid(fig,[x+.229,.542,.196,.082],rate,col)
            txt(fig,x+.227,.53,f"About {n} pressures per 100",10.6,INK,"bold")
            txt(fig,x+.017,.49,"Schematic direction and relative movement; not a play trajectory.",8.5,MUTED)
        # A single shared contrast, computed before rounding.
        rect(fig,.045,.394,.909,.053,INK,radius=.009)
        txt(fig,.062,.42,f"{orig.joint_profile_spread_pp:.2f} percentage-point difference",17,PAPER,"bold",va="center")
        txt(fig,.937,.42,f"95% interval: {orig.ci_lower_pp:.2f} to {orig.ci_upper_pp:.2f} pp",11,LIGHT,ha="right",va="center")
        # Original 3x3 heatmap and small robustness chart.
        txt(fig,.045,.372,"The full movement picture",15,INK,"bold")
        txt(fig,.045,.343,"Estimated pressure by retreat depth × side-to-side speed",10,MUTED)
        ax=fig.add_axes([.107,.119,.391,.184])
        lv=["Low","Middle","High"]
        ordered=cells.set_index(["depth_group","lateral_group"]).reindex(pd.MultiIndex.from_product([lv,lv]))
        z=ordered.standardized_pressure_pct.to_numpy().reshape(3,3)
        ns=ordered.opportunities.to_numpy().reshape(3,3)
        ax.imshow(z,cmap=pressure_cmap(),norm=Normalize(0,max(15,z.max())),aspect="auto")
        for i in range(3):
            for j in range(3):
                dark= z[i,j]>10.8
                ax.text(j,i-.095,f"{z[i,j]:.2f}%",fontsize=13,weight="bold",ha="center",va="center",color=PAPER if dark else INK)
                ax.text(j,i+.23,f"n={int(ns[i,j]):,}",fontsize=8,ha="center",va="center",color=PAPER if dark else INK)
        for i,j,col in [(0,2,TEAL),(2,0,INK)]:
            ax.add_patch(Rectangle((j-.49,i-.49),.98,.98,fill=False,edgecolor=col,lw=2))
        ax.set_xticks(range(3),lv);ax.xaxis.tick_top();ax.tick_params(length=0,pad=3,labelsize=9.7)
        ax.set_yticks(range(3),lv);ax.set_ylabel("Retreat depth",fontsize=10)
        for s in ax.spines.values():s.set_visible(False)
        for k in [.5,1.5]:
            ax.axhline(k,color=PAPER,lw=2);ax.axvline(k,color=PAPER,lw=2)
        txt(fig,.545,.372,"Does it hold up in context?",15,INK,"bold")
        txt(fig,.545,.343,"Difference between the highlighted profiles (pp)",10,MUTED)
        forest=fig.add_axes([.737,.132,.207,.17])
        ym=[2,1,0]
        los=c.ci_lower_pp.to_numpy();his=c.ci_upper_pp.to_numpy();vals=c.joint_profile_spread_pp.to_numpy()
        right=max(15,float(his.max())+1);left=min(0,float(los.min())-1)
        forest.set_xlim(left,right);forest.set_ylim(-.5,2.5)
        forest.axvline(0,c=MUTED,lw=1,ls="--")
        for i,r in c.iterrows():
            y=ym[i];color=TEAL if i==0 else SLATE
            forest.errorbar(r.joint_profile_spread_pp,y,xerr=[[r.joint_profile_spread_pp-r.ci_lower_pp],[r.ci_upper_pp-r.joint_profile_spread_pp]],
                fmt="o",color=color,capsize=3,lw=1.7,ms=6,zorder=3)
            yf=.132+.17*(y+.5)/3
            txt(fig,.545,yf+.011,["Original model","Added pre-snap context","Added context + one rusher"][i],10.1,INK,"bold",va="center")
            txt(fig,.545,yf-.012,f"{vals[i]:.2f} pp  ·  {int(r.opportunities):,} opp.",9,MUTED,va="center")
        forest.set_yticks([]);forest.set_xlabel("Percentage points",fontsize=9.5,labelpad=2);forest.grid(axis="x",color=GRID,lw=.7)
        for s in ["left","top","right"]:forest.spines[s].set_visible(False)
        txt(fig,.045,.084,"Not a protection rule: different assignments and play contexts may explain some of the association.",11,INK,"bold")
        txt(fig,.045,.052,"Original model adjusts for actual alignment, formation and season; sensitivity adds down, distance and receiver alignment. "
            "Dots are rounded model rates, not observed plays.\nLow/high = outer position-relative quintiles; middle = central three. Cell n is observed support. "
            "95% intervals are conditional, player/game-clustered; scheme is unobserved.",8.6,MUTED,linespacing=1.4)
        return fig

TRAIT_COPY=[
    ("Drop · early retreat depth","How far did he retreat after movement began?","yd","Does his set match the assignment?"),
    ("Mirror · fast lateral movement","How fast did he move side to side? (P90)","yd/s","Can he mirror without opening a lane?"),
    ("Wave · braking rate","How quickly did he slow at direction changes?","yd/s²","Can he stop without losing balance?"),
    ("Wave · reacceleration rate","How quickly did he build speed after a reversal?","yd/s²","Can he redirect while protecting the pocket?"),
]

def validate_f06(points,attempts,context):
    if len(points)!=8 or points.duplicated(["nfl_id","feature"]).any() or set(points.nfl_id)!=set(IDS) or set(points.feature)!=set(TRAITS):
        raise ValueError("Expected approved eight player-trait values.")
    if len(context)!=2 or set(context.nfl_id)!=set(IDS) or not context.actual_alignment.eq("C").all() or not np.allclose(context.alignment_share_pct,100):
        raise ValueError("Expected two approved centers and verified NFL context.")
    if not points.reference_n.eq(11).all() or not np.allclose(context.pressure_rate_pct-context.expected_pressure_pct,context.pressure_over_expected_pp,atol=1e-6):
        raise ValueError("F06 reference group or POE arithmetic differs.")
    for row in points.itertuples():
        a=attempts.loc[attempts.nfl_id.eq(row.nfl_id)&attempts.feature.eq(row.feature)]
        if len(a)!=row.recordings or not np.isclose(a.value.median(),row.value,atol=1e-6):
            raise ValueError("F06 recording support/aggregation differs.")
    return points.set_index(["nfl_id","feature"]),context.set_index("nfl_id")

def plot_story_f06(points,attempts,context):
    p,c=validate_f06(points,attempts,context)
    with publication_context():
        fig=plt.figure(figsize=(13,8.8))
        banner(fig,"SCOUTING LENS  /  2024 INTERIOR OL",
               "Different movement traits. Same NFL position.",
               "Zach Frazier and Cooper Beebe  ·  Selected descriptive comparison, not a scouting grade or draft projection")
        # Matched player headers; no arbitrary grade, score, logos or likenesses.
        for j,pid in enumerate(IDS):
            x=.045+j*.466;col=[SLATE,BLUE][j];r=c.loc[pid]
            rect(fig,x,.688,.443,.1,col)
            txt(fig,x+.018,.770,r.display_name,21,PAPER,"bold")
            txt(fig,x+.018,.724,"Center  |  2024 Combine",10.5,PAPER)
        txt(fig,.045,.658,"What they showed at the Combine",15,INK,"bold")
        txt(fig,.954,.654,"Observed measurements, not grades",10.2,MUTED,ha="right")
        for i,(feature,(label,meaning,unit,question)) in enumerate(zip(TRAITS,TRAIT_COPY)):
            top=.626-i*.082
            rect(fig,.045,top-.072,.909,.071,PANEL if i%2==0 else PAPER)
            # Value / support / common meaning; numbers in equal positions.
            for j,pid in enumerate(IDS):
                r=p.loc[pid,feature]; col=[SLATE,BLUE][j];x=[.135,.866][j]
                txt(fig,x,top-.006,f"{r.value:.2f}",22,col,"bold",ha="center")
                txt(fig,x,top-.039,unit,10,MUTED,ha="center")
            txt(fig,.5,top-.006,label,12,INK,"bold",ha="center")
            txt(fig,.5,top-.029,meaning,9.3,MUTED,ha="center")
            # Film question is explicitly a question, not an inferred weakness or trait grade.
            txt(fig,.5,top-.049,"Film: "+question,10,TEAL,"bold",ha="center")
        txt(fig,.045,.282,"Later NFL performance",15,INK,"bold")
        txt(fig,.954,.279,"Pressure allowed compared with model expectation",10.2,MUTED,ha="right")
        for j,pid in enumerate(IDS):
            r=c.loc[pid];x=.045+j*.466
            rect(fig,x,.124,.443,.133,PANEL)
            txt(fig,x+.016,.245,r.display_name,11.5,[SLATE,BLUE][j],"bold")
            sign="below" if r.pressure_over_expected_pp<0 else "above"
            txt(fig,x+.016,.218,f"{abs(r.pressure_over_expected_pp):.2f} pp {sign}",20,TEAL if sign=="below" else BRICK,"bold")
            txt(fig,x+.016,.182,"expected pressure",10,MUTED)
            txt(fig,x+.245,.218,f"{r.pressure_rate_pct:.2f}% observed",11,INK,"bold")
            txt(fig,x+.245,.193,f"{r.expected_pressure_pct:.2f}% expected",10.5,MUTED)
            txt(fig,x+.016,.148,f"{int(r.opportunities):,} opportunities  ·  {int(r.games)} games  ·  all at center",10,MUTED)
        txt(fig,.045,.102,"Takeaway: larger drill numbers do not automatically identify the more effective blocker.",12.3,INK,"bold")
        drops=[" / ".join(f"{v:.2f}" for v in attempts.loc[attempts.nfl_id.eq(pid)&attempts.feature.eq(TRAITS[0]),"value"]) for pid in IDS]
        events=[int(p.loc[pid,TRAITS[2]].event_count) for pid in IDS]
        txt(fig,.045,.067,f"Drop: two attempts each ({drops[0]} vs {drops[1]} yd); Mirror and Wave: one each; Wave reversals: {events[0]} vs {events[1]}. "
            "P90 = 90th percentile of absolute lateral velocity.\nNFL expected pressure is game-cross-fitted "
            "and context-based; pp = percentage points. Film questions are prompts, not observed technique or validated projections.",8.6,MUTED,linespacing=1.4)
        return fig

def corridor_box(ax,group):
    spec=GEOMETRIES[group];x,y,w,h=spec["bounds"]
    ax.add_patch(Rectangle((x,y),w,h,facecolor="#90C9AB",alpha=.20,edgecolor=LIGHT,ls="--",lw=1.5,zorder=2))
    ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor=LIGHT,ls="--",lw=1.3,zorder=3))

def plot_story_f07():
    with publication_context():
        fig=plt.figure(figsize=(13,8.8))
        banner(fig,"PROPOSED COMBINE TEST  /  UNTESTED",
               "Can a lineman move well within an assigned task?",
               "Adaptive Pass Protection Test  ·  Position-aware Mirror concept  ·  A non-contact pilot, not a validated grading system")
        txt(fig,.045,.783,"One rep, four football actions",15,INK,"bold")
        stages=[("1","Set your depth","Acquire the assigned corridor."),
                ("2","React to the cue","Timed, random left/right cue."),
                ("3","Brake on counter-cue","Respond to a direction change."),
                ("4","Redirect and recover","Change direction; stay in zone.")]
        path=GEOMETRIES["Interior OL"]["path"]
        for i,(num,title,desc) in enumerate(stages):
            x=.045+i*.2325
            rect(fig,x,.459,.21,.282,PANEL)
            txt(fig,x+.01,.728,num,18,TEAL,"bold")
            txt(fig,x+.04,.727,title,12,INK,"bold")
            ax=field(fig,[x+.012,.53,.186,.154],xlim=(-2.8,2.8),ylim=(-.35,2.8),startline=0)
            corridor_box(ax,"Interior OL")
            # Cumulative schematic path, not tracking. Current motion emphasized.
            segments=[(path[0],path[1]),(path[1],path[2]),(path[2],path[3]),(path[3],path[4])]
            for j,(a,b) in enumerate(segments[:i+1]):
                if j<i:
                    ax.plot([a[0],b[0]],[a[1],b[1]],color=LIGHT,alpha=.35,lw=2,zorder=3)
                elif i==2:
                    ax.plot([a[0],b[0]],[a[1],b[1]],color=GOLD_LIGHT,lw=3,zorder=4)
                else:
                    arrow(ax,a,b,color=PAPER,lw=3,rad=.1 if i in (1,3) else 0)
            token(ax,segments[i][1] if i==2 else segments[i][0],s=190)
            if i!=2:
                ax.scatter(*segments[i][1],s=44,color=LIGHT,zorder=5)
            if i==1:
                arrow(ax,path[1],(-path[2][0],path[2][1]),color=LIGHT,lw=1.4,ls="--",alpha=.65)
                ax.text(0,2.45,"LEFT OR RIGHT",fontsize=7.6,color=LIGHT,ha="center",weight="bold")
            if i==2:
                ax.text(.0,2.5,"COUNTER-CUE",fontsize=8,color=GOLD_LIGHT,ha="center",weight="bold")
                # Gold halt ring marks the task event, not a measured speed.
                ax.scatter(*path[3],s=345,facecolors="none",edgecolors=GOLD_LIGHT,linewidths=2,zorder=8)
            txt(fig,x+.012,.509,desc,10,INK)
            if i==0: txt(fig,x+.012,.483,"Measure depth adherence",9.0,TEAL,"bold")
            if i==1: txt(fig,x+.012,.483,"Measure cue latency",9.0,TEAL,"bold")
            if i==2: txt(fig,x+.012,.483,"Measure braking",9.0,TEAL,"bold")
            if i==3: txt(fig,x+.012,.483,"Measure recovery + consistency",8.8,TEAL,"bold")
        txt(fig,.045,.427,"Same task, position-specific setup",15,INK,"bold")
        txt(fig,.045,.401,"Candidate geometry only: coach-led pilot before setting dimensions.",10,MUTED)
        for j,group in enumerate(["Interior OL","Tackle"]):
            x=.045+j*.222
            txt(fig,x,.372,group,12,INK,"bold")
            ax=field(fig,[x,.169,.207,.174],xlim=(-3.0,3.0),ylim=(-.4,3.5),startline=0)
            corridor_box(ax,group)
            a,b=GEOMETRIES[group]["path"][:2];token(ax,a,s=190);arrow(ax,a,b,color=PAPER)
            txt(fig,x,.156,["Shallower candidate corridor","Deeper, wider candidate corridor"][j],9.3,MUTED)
        rect(fig,.505,.130,.449,.274,PANEL)
        txt(fig,.523,.386,"What scouts could measure",15,INK,"bold")
        items=[("Depth control","Reach and stay in the assigned corridor."),
               ("Lateral mobility","Side-to-side speed within the assigned corridor."),
               ("Responsiveness","Correct direction and cue-to-motion delay."),
               ("Recovery","Brake, change direction and regain speed."),
               ("Consistency","Repeatability across trials and both sides.")]
        for i,(label,desc) in enumerate(items):
            y=.349-i*.042
            txt(fig,.523,y,label,10.4,TEAL,"bold")
            txt(fig,.523,y-.020,desc,9.5,INK)
        txt(fig,.045,.102,"Before adoption: standardize → pilot with coaches → test repeatability → validate on a future independent class.",11.5,INK,"bold")
        txt(fig,.045,.064,"Paths, field marks and corridors are illustrative, not yard dimensions or observed trajectories. "
            "Log synchronized external cues, direction, tracking and valid repetitions.\n"
            "No cutoffs, grade weights, proof of prediction or claim of drill superiority. The study motivates the test; its predictive benefit remains untested.",8.6,MUTED,linespacing=1.4)
        return fig
