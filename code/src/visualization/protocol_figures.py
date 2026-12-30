"""F07: proposed position-aware Mirror protocol, explicitly not tested."""
import pandas as pd
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from src.visualization.style import plt, INK, MUTED, GRID, PANEL, SLATE, TEAL, BLUE, GOLD, PAPER, heading, footer, publication_context

F07="F07_position_aware_mirror_protocol"
PROTOCOL_VERSION="1.0"
# These are schematic layout coordinates, NOT yards, clinical thresholds or measured trajectories.
GEOMETRIES={
    "Interior OL":{"bounds":(-1.9,.40,3.8,1.55),"path":[(0,0),(0,.9),(1.45,1.05),(1.65,1.15),(.2,1.1)],"label":"Pilot a shallower depth corridor"},
    "Tackle":{"bounds":(-2.45,.40,4.9,2.8),"path":[(0,0),(.3,2.05),(1.95,2.35),(2.2,2.45),(.55,2.35)],"label":"Pilot a deeper, wider corridor"},
}
MEASUREMENTS=[
    ("Depth acquisition","Signed depth at cue / fixed window","Task geometry; not minimum depth"),
    ("Lateral response","P90 absolute lateral velocity","Correct direction and corridor adherence"),
    ("Braking + recovery","Redirection time; braking / reacceleration","Detected event support and repeatability"),
    ("Cue response","Cue-to-motion latency, correct-direction rate","Requires synchronized cue metadata"),
    ("Consistency","Across-rep median and spread, both sides","Test–retest reliability before grading"),
]


def proposal_tables():
    measures=pd.DataFrame(MEASUREMENTS,columns=["dimension","candidate_measure","interpretation_or_requirement"])
    measures["status"]="Proposed; untested"
    coords=pd.DataFrame([dict(position_group=g,landmark=i,x_schematic=x,y_schematic=y,units="schematic only; not yards")
                         for g,spec in GEOMETRIES.items() for i,(x,y) in enumerate(spec["path"])])
    design=pd.DataFrame([
        ("Geometry","Pilot position-specific corridors; no adopted dimensions or ideal depth."),
        ("Cue","Standardized initial-set instruction; externally timed randomized left/right cue and counter-cue; log exact timestamps."),
        ("Repetitions","Balance and randomize directions; repeat multiple valid trials and a separate repeat session. Pilot counts and timing."),
        ("Tracking","Collect timestamped position at 10 Hz or higher if feasible; synchronize cue logs and any contact metadata."),
        ("Quality","Record missing frames, cue compliance, zone exits and supported reversal events; report invalid trials explicitly."),
        ("Validation","Estimate within-player and test–retest reliability, then preregister and test incremental prediction vs conventional and physical baselines on a future independent draft class."),
        ("Scope","Untested proposal; no calibrated dimensions, cutoffs, score weights, or expected benefit established.")
    ],columns=["design_component","proposal"])
    return measures,coords,design


def plot_f07():
    with publication_context():
        fig=plt.figure(figsize=(11.4,7.65))
        heading(fig,"F07  /  PROPOSED COMBINE PROTOCOL","Test movement against a position-specific task",
                "Position-aware Mirror concept  |  Untested proposal · geometry illustrative, not to scale")
        fig.text(.055,.774,"One task sequence; two candidate depth corridors",fontsize=13,weight="bold")
        for j,(group,spec) in enumerate(GEOMETRIES.items()):
            ax=fig.add_axes([.065+j*.46,.38,.41,.335])
            ax.set_xlim(-3,3);ax.set_ylim(-.4,4.2);ax.set_aspect("equal",adjustable="box");ax.axis("off")
            ax.add_patch(Rectangle((spec["bounds"][0],spec["bounds"][1]),spec["bounds"][2],spec["bounds"][3],
                                   facecolor=PANEL,edgecolor=GRID,lw=1.5,ls="--"))
            ax.axhline(0,color=MUTED,lw=1,ls=":")
            ax.text(-2.95,.10,"Start line",fontsize=8,color=MUTED)
            path=spec["path"]
            ax.plot(*path[0],"o",markerfacecolor=PAPER,markeredgecolor=INK,ms=9,mew=1.7,zorder=5)
            for i,(p,q) in enumerate(zip(path[:-1],path[1:])):
                arrow=FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=13,color=[SLATE,TEAL,GOLD,BLUE][i],
                                      lw=2.6,shrinkA=4,shrinkB=4,zorder=4,connectionstyle="arc3,rad="+str([0,.10,0,.12][i]))
                ax.add_patch(arrow)
            ax.scatter(*path[1],s=46,color=TEAL,edgecolor=PAPER,zorder=6)
            ax.scatter(*path[3],s=65,marker="D",color=GOLD,edgecolor=PAPER,zorder=6)
            ax.text(path[1][0]-.18,path[1][1]+.15,"Cue",fontsize=9,weight="bold",color=TEAL,ha="right")
            ax.text(path[3][0]+.10,path[3][1]+.13,"Counter-cue",fontsize=8.5,color=GOLD,ha="left")
            # Dashed mirror shows another randomized direction, not an observation.
            ax.add_patch(FancyArrowPatch(path[1],(-path[2][0],path[2][1]),arrowstyle="-|>",mutation_scale=11,
                                        color=SLATE,lw=1.3,linestyle="--",connectionstyle="arc3,rad=-.1"))
            ax.text(-2.95,4.10,group,fontsize=13,weight="bold",va="top")
            ax.text(-2.95,3.81,spec["label"],fontsize=9,color=MUTED,va="top")
        fig.text(.055,.355,"Task sequence",fontsize=11,weight="bold")
        for x,n,l,c in [(.20,"1","Acquire depth",SLATE),(.39,"2","Random lateral cue",TEAL),(.61,"3","Brake / counter-cue",GOLD),(.80,"4","Redirect / recover",BLUE)]:
            fig.text(x,.355,n,fontsize=10,weight="bold",color=c)
            fig.text(x+.017,.355,l,fontsize=9.4,color=INK)
        fig.text(.055,.298,"Record what the current data cannot isolate",fontsize=13,weight="bold")
        columns=[
            ("Standardize","Cue timing and task geometry\nRandomize left/right; repeat attempts\nLog cues with tracking timestamps"),
            ("Measure","Depth within the assigned corridor\nLateral speed, brake and redirect\nCue latency and across-rep spread"),
            ("Validate","Pilot geometry and reliability first\nCompare with conventional baselines\nTest on a future independent class"),
        ]
        for i,(title,body) in enumerate(columns):
            x=.055+i*.303
            fig.patches.append(FancyBboxPatch((x,.126),.282,.14,boxstyle="round,pad=.007,rounding_size=.009",transform=fig.transFigure,facecolor=PANEL,edgecolor="none",zorder=-1))
            fig.text(x+.012,.251,title,fontsize=11,weight="bold",color=TEAL,va="top")
            fig.text(x+.012,.222,body,fontsize=9.4,linespacing=1.55,color=INK,va="top")
        footer(fig,["Solid arrows illustrate an example cue sequence; dashed arrow illustrates the alternate randomized direction. No observed trajectory is shown.",
                    "Pilot candidate geometry, cue timing, rep counts, 10 Hz or higher synchronized tracking, compliance and event support before establishing any score.",
                    "Neither minimal retreat nor maximal lateral velocity alone defines success. The present study motivates this protocol; its predictive benefit is untested."])
        return fig
