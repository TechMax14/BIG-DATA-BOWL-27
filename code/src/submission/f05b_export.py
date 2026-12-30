"""Stage 16 supplemental F05b export. No edits to the sealed V5 packet."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import re
import shutil
from src.submission import v5_stages as v5

SUBDIR = "submission/v5_exports"
NAME = "F05b_player_comparison.png"
MANIFEST = "submission_manifest_16_exports.json"
V5_MANIFEST_SHA = "82d38d5775b6b6f2b5e56fa24e39fac058f5045e04a3298dacc07f6168818ad8"


def validate_target(output_dir, folder):
    expected = v5.safe_path(output_dir, SUBDIR)
    v5.require(Path(folder).resolve() == expected.resolve(), "F05b writes only to submission/v5_exports.")
    return expected


def verify_parent(output_dir):
    source = v5.ASSETS.resolve()
    seal = v5.verify_v5_inputs(source)
    parent = v5.safe_path(output_dir, v5.SUBMISSION_DIR)
    manifest_path = v5.verify_file(parent, v5.MANIFEST, V5_MANIFEST_SHA)
    m = v5.read_json(manifest_path)
    expected = dict(m["output_sha256"])
    expected[v5.MANIFEST] = V5_MANIFEST_SHA
    v5.require(v5.tree_hashes(parent) == expected, "Frozen V5 packet differs; preserve and review.")
    v5.require(m["source"]["publication_stage_sha256"] == v5.sha(Path(v5.__file__)),
               "V5 publication module changed.")
    v5.check_html(parent / v5.PUBLISH_NAME, seal)
    return source, expected


def approved_outcomes(source):
    # Read the exact selected retrospective values from the sealed approved HTML.
    html = (source / "approved_v5.html").read_text(encoding="utf-8")
    found = re.findall(r"<strong>(−[0-9.]+ pp)</strong><small>(Frazier|Beebe) · NFL POE · ([0-9,]+) opportunities</small>", html)
    v5.require(found == [("−2.11 pp", "Frazier", "1,090"), ("−0.90 pp", "Beebe", "1,066")],
               "Approved F05 NFL outcome anchors changed.")
    return [(name, value, opp) for value, name, opp in found]


def render(source, out):
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import FancyBboxPatch
    from PIL import Image
    outcomes = approved_outcomes(source)
    with matplotlib.rc_context({"font.family": "DejaVu Sans"}):
        _draw(source, out, outcomes, matplotlib, Figure, FigureCanvasAgg, FancyBboxPatch, Image)
    with Image.open(out) as im:
        v5.require(im.size == (3600, 3270), "Unexpected PNG dimensions.")
        im.verify()


def _draw(source, out, outcomes, matplotlib, Figure, FigureCanvasAgg, FancyBboxPatch, Image):
    def rows(name):
        with (source/'assets/evidence'/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
    traits=rows('F05_trait_profile.csv')
    players={r['nfl_id']:r for r in rows('prospect_metadata.csv')}
    A='57172'; B='57194'
    bg='#172b35'; card='#203b47'; text='#f4fbfa'; muted='#c1d1d6'; line='#4c6672'; teal='#83d7c8'; gold='#f3c77f'; fill_a='#56b9aa'; fill_b='#d8a557'; track='#344d58'
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','text.color':text,'figure.facecolor':bg,'savefig.facecolor':bg})
    fig=Figure(figsize=(12,10.9),dpi=300,facecolor=bg)
    FigureCanvasAgg(fig)
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
    def txt(x,y,s,size=12,color=text,weight='normal',ha='left',va='center'):
        return ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va=va)
    def rect(x,y,w,h,fc,ec='none',lw=1,rounding=.009):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={rounding}',facecolor=fc,edgecolor=ec,lw=lw))
    def rule(y,x1=.044,x2=.956):ax.plot([x1,x2],[y,y],color=line,lw=.7)
    txt(.045,.967,'F05b  /  SCOUTING THROUGH A MOVEMENT PROFILE',13,teal,'bold')
    txt(.045,.927,'Player vs. player',29,weight='bold')
    txt(.045,.887,'2024 Combine  ·  Pre-draft positions shown',13,muted)
    # Two compact specimen cards, preserving the original portraits and source values.
    for i,(pid,color,file) in enumerate([(A,teal,'Zach-Frazier-OL-WestVirginia.webp'),(B,gold,'Cooper-Beebe-OL-KansasState.webp')]):
        x=.044+i*.468
        m=players[pid]
        rect(x,.663,.444,.194,card,line)
        # original portrait as-is, no retouching
        ia=fig.add_axes([x+.015,.692,.170,.137],facecolor=card)
        with Image.open(source/'portraits'/file) as im: ia.imshow(im.convert('RGBA'))
        ia.axis('off')
        tx=x+.20
        txt(tx,.828,m['name'],17,color,'bold')
        txt(tx,.801,f"2024 · {m['college']} · {m['position']}",10.4,muted)
        vals=[('HEIGHT',m['height']),('WEIGHT',m['weight_lb']+' lb'),('BENCH · 225 LB',m['bench_reps_225lb']+' reps'),('40 YARD',m['forty_combine_s']+' s  ·  Combine' if m['forty_combine_s'] else 'N/A · Combine\n'+m['forty_pro_day_s']+' s · Pro day')]
        for j,(label,v) in enumerate(vals):
            y=.775-j*.024
            txt(tx,y,label,8.2,muted,'bold')
            txt(x+.425,y,v,9.7,text,'bold','right')
    txt(.5,.637,'Movement magnitude ranks · 11 measured 2024 IOL prospects',14,weight='bold',ha='center')
    txt(.5,.610,'Rank 1 = largest measured magnitude, not best performance',11.5,muted,ha='center')
    txt(.044,.578,'← Greater magnitude',9.7,muted)
    txt(.956,.578,'Greater magnitude →',9.7,muted,ha='right')
    labels=[('Early set depth','Backward displacement at 1 s'),('Fast lateral speed','90th percentile of side-to-side speed'),('Braking','How rapidly lateral speed decreases'),('Reacceleration','How rapidly lateral speed increases after reversal')]
    for i,(a,(label,meaning)) in enumerate(zip([r for r in traits if r['side']=='a'],labels)):
        b=next(r for r in traits if r['side']=='b' and r['feature']==a['feature'])
        y=.555-i*.082
        rule(y)
        txt(.5,y-.019,label,13,weight='bold',ha='center')
        txt(.5,y-.038,a['unit'],10.5,muted,ha='center')
        # wrap longer descriptions into two lines and keep away from bars
        if i==1: meaning='90th percentile of\nside-to-side speed'
        if i==2: meaning='How rapidly lateral\nspeed decreases'
        if i==3: meaning='Lateral speed increase\nafter reversal'
        txt(.5,y-.057,meaning,9.2,muted,ha='center')
        for r,left,c in [(a,True,fill_a),(b,False,fill_b)]:
            p=float(r['percentile']); n=int(r['reference_n']); rank=n+.5-n*p/100
            shown=f'{rank:.1f}'.removesuffix('.0')
            lo=.044 if left else .65; w=.306
            txt(lo+w if left else lo,y-.020,f'{float(r["value"]):.2f}',21,weight='bold',ha='right' if left else 'left')
            txt(lo if left else lo+w,y-.020,f'Rank {shown}/{n}',10.8,muted,ha='left' if left else 'right')
            rect(lo,y-.054,w,.014,track,rounding=.002)
            bar=w*p/100
            rect(lo+w-bar if left else lo,y-.054,bar,.014,c,rounding=.002)
    rule(.227)
    txt(.045,.208,'LATER NFL PERFORMANCE',11.5,teal,'bold')
    txt(.956,.208,'Retrospective outcomes, not Combine forecasts',10.3,muted,ha='right')
    for x,(name,value,opp),color in zip((.044,.512),outcomes,(teal,gold)):
        rect(x,.126,.444,.062,card,line)
        txt(x+.014,.157,value,23,color,'bold')
        txt(x+.429,.167,name+' · NFL POE',11.5,weight='bold',ha='right')
        txt(x+.429,.145,opp+' opportunities',10.2,muted,ha='right')
    txt(.045,.109,'POE = pressure over expected (pp); negative = below the context model’s expected attributed pressure rate.',10.3,muted)
    notes=[
    'Bars show midpoint percentiles; largest-first ranks average ties. Two Drop recordings and one Wave and Mirror per player.',
    'Frazier had 3 detected Wave lateral reversals; Beebe had 2. Lower braking magnitude does not establish worse technique.',
    'Conventional metadata is supplemental, not used to recalculate movement traits. Frazier’s 40 time is a pro-day result.',
    'Prospect/testing context: NFL draft tracker, USA TODAY and Draft Scout. Movement and NFL outcomes: competition data.'
    ]
    for i,s in enumerate(notes):txt(.045,.085-i*.017,s,9.6,muted)
    fig.savefig(out,dpi=300,pad_inches=0)
    fig.clear()


def run_export(output_dir, folder):
    import matplotlib
    import PIL
    output_dir = Path(output_dir)
    folder = validate_target(output_dir, folder)
    source, parent_before = verify_parent(output_dir)
    print("[PASS] Approved V5 seal and complete Stage 16 publication inventory.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".f05b-build-") as tmp:
        ready = Path(tmp)
        render(source, ready / NAME)
        repeat = ready / "repeat.png"
        render(source, repeat)
        v5.require(v5.sha(repeat) == v5.sha(ready / NAME), "Non-deterministic PNG on this environment.")
        repeat.unlink()
        manifest = dict(stage="16-supplemental", figure="F05b", title="Player vs. player",
                        source_v5_manifest_sha256=V5_MANIFEST_SHA,
                        source_v5_html_sha256=v5.APPROVED_HTML,
                        exporter_sha256=v5.sha(Path(__file__)),
                        renderer=dict(matplotlib=matplotlib.__version__, pillow=PIL.__version__),
                        dimensions=[3600,3270], dpi=300, no_research_refit=True,
                        public_release_cleared=False, output_sha256={NAME:v5.sha(ready / NAME)})
        (ready / MANIFEST).write_bytes((json.dumps(manifest, indent=2, sort_keys=True)+"\n").encode("utf-8"))
        v5.require(verify_parent(output_dir)[1] == parent_before, "V5 changed during export.")
        expected = v5.tree_hashes(ready)
        folder.mkdir(exist_ok=True)
        if any(folder.iterdir()):
            v5.require(v5.tree_hashes(folder) == expected,
                       "Existing F05b export differs; preserve it and review.")
            print("[PASS] Existing export matches fresh rendering; no overwrite.")
        else:
            created = []
            try:
                for rel in (NAME, MANIFEST):
                    dst = v5.safe_path(folder, rel)
                    with (ready / rel).open("rb") as inp, dst.open("xb") as out:
                        created.append(dst)
                        shutil.copyfileobj(inp, out)
                v5.require(v5.tree_hashes(folder) == expected, "Published export changed.")
                v5.require(verify_parent(output_dir)[1] == parent_before, "V5 changed during export.")
            except BaseException:
                for dst in reversed(created):
                    try: dst.unlink()
                    except OSError as exc: print(f"[WARN] Preserve and inspect incomplete output {dst}: {exc}")
                raise
    print("[PASS] Two renders match; 3600 × 3270 at 300 DPI. Frozen V5 unchanged.")
    print(f"Exports: {folder}\nPASS: Stage 16 supplemental F05b export.")
    return True
