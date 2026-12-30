"""Render approved V3 article. No science or filesystem writes on import."""
from pathlib import Path
import base64, html, re, csv

def render_v3(assets: Path, image_root: Path) -> str:
    specs = {
     'F01': ('opening','F01_two_first_seconds','Two first seconds by Joe Alt','Same blocker, same game, two selected opportunities. Movement is observed from the snap; pressure attribution occurs later. Both tracks share a snap-relative coordinate system.', 'F01_Joe_Alt_replay','F01_replay_start'),
     'F02': ('opening','F02_movement_pressure','Early movement and pressure','All nine relative movement profiles and observed support. Model-estimated pressure rates, not raw cell rates; the three context checks preserve the focal contrast.',None,None),
     'F03': ('combine','F03_three_drills','Three drills, three movement tasks','Guyton’s four recorded examples. The existing drill paths are shown on their original scales and in drill-specific phases; estimated onset is not a logged cue.',None,None),
     'F04': ('combine','F04_combine_to_nfl','Does Combine movement translate?','Read the player comparison first, then the five movement relationships and the prediction-error comparison. Lower error is better; uncertainty includes no gain.',None,None),
     'F05': ('scouting','F05_scouting_review','Scouting through a movement profile','Magnitude ranks within an 11-player reference group are not grades. NFL outcomes are shown separately from Combine measurements.',None,None),
     'F06': ('app','F06_position_demands','Three positions, overlapping demands','Actual center, guard and tackle alignments. Equal player weights; ranges show observed movement, not confidence intervals. The 95% contrast interval is separate.',None,None),
     'F07': ('app','F07_APP_position_protocol','The Adaptive Pass Protection Test','Proposed non-contact task; illustrative left and right assignments and adjustable depth bands. Paths, widths and timing are not measured or validated; the center straight-set option is a candidate third task.','F07_APP_position_demo','F07_APP_position_poster'),
    }
    def data(p,mime):
     return 'data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode()
    def fmt(s):
     s=html.escape(s)
     return re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',s)
    def figure(fid):
     folder,stem,title,caption,video,poster = specs[fid]
     f=assets/'figures'
     im=data(f/(stem+'.png'),'image/png')
     still=f'<div class="still" id="{fid}-still"><img src="{im}" alt="{html.escape(title)}. {html.escape(caption)}"></div>'
     controls=''
     media=''
     comparison=''
     if fid=='F01': comparison='<div class="duration"><div><strong>Play 1222 · 2.45 s</strong><small>Recorded dropback duration</small></div><div><strong>Play 1868 · 2.65 s</strong><small>Recorded dropback duration</small></div></div>'
     if video:
      desc='Observed movement replay' if fid=='F01' else 'Illustrative APP animation'
      default_video = fid=='F01'
      controls=f'<div class="switch" role="group" aria-label="Choose {fid} view"><button type="button" data-view="motion" aria-pressed="{str(default_video).lower()}">▶ {desc}</button><button type="button" data-view="still" aria-pressed="{str(not default_video).lower()}">Static comparison</button></div>'
      media=f'<div class="motion" id="{fid}-motion"'+('' if default_video else ' hidden')+f'><video controls playsinline preload="none" poster="{data(f/(poster+".png"),"image/png")}" aria-label="{html.escape(desc)}"><source src="{data(assets/'media'/(video+".mp4"),"video/mp4")}" type="video/mp4">Use the static comparison if playback is unavailable.</video></div>'
      if default_video: still=still.replace('class="still"','class="still" hidden',1)
     if fid=='F05':
      controls='<div class="switch" role="group" aria-label="Choose F05 view"><button type="button" data-view="still" aria-pressed="true">Scientific profile</button><button type="button" data-view="motion" aria-pressed="false">Player vs. player</button></div>'
      with (assets/'evidence'/'F05_trait_profile.csv').open(encoding='utf-8',newline='') as src: rows=list(csv.DictReader(src))
      labels={'drop':'Early set depth','mirror':'Fast lateral speed'}
      charts=[]
      for a in [r for r in rows if r['side']=='a']:
       b=next(r for r in rows if r['side']=='b' and r['feature']==a['feature'])
       x,y=float(a['percentile']),float(b['percentile'])
       label=labels.get(a['drill'], 'Braking' if 'braking' in a['feature'] else 'Reacceleration')
       unit=a['unit']
       # Independent, mirrored bars use the same 0–100 magnitude-percentile scale.
       def stat(r,rank,side):
        n=int(r['reference_n']); descending=n+.5-n*rank/100
        assert 1-1e-8<=descending<=n+1e-8
        shown=f'{descending:.1f}'.removesuffix('.0')
        return f'<div class="compare-stat {side}"><div class="compare-numbers"><strong>{float(r["value"]):.2f}</strong><span>Rank {shown}/{n}</span></div><div class="bar-bg" role="img" aria-label="{rank:.1f} percentile of measured magnitude; largest-first midpoint rank {shown} of {n}"><div class="bar-fill" style="width:{rank}%"></div></div></div>'
       charts.append(f'<div class="compare-row">{stat(a,x,"left") }<div class="metric-title"><strong>{label}</strong><small>{unit}</small></div>{stat(b,y,"right")}</div>')
      frazier=data(image_root/'Zach-Frazier-OL-WestVirginia.webp','image/webp')
      beebe=data(image_root/'Cooper-Beebe-OL-KansasState.webp','image/webp')
      with (assets/'evidence'/'prospect_metadata.csv').open(encoding='utf-8',newline='') as f:
       metadata={r['nfl_id']:r for r in csv.DictReader(f)}
      def player(nfl_id,portrait,alt,color):
       m=metadata[nfl_id]
       timing=(m['forty_combine_s']+' s <small>Combine</small>') if m['forty_combine_s'] else ('— <small>Combine</small><br>'+m['forty_pro_day_s']+' s <small>Pro day</small>')
       return f'<div class="player {color}"><div class="portrait-frame"><img class="portrait" src="{portrait}" alt="{alt}"></div><span class="player-name {color}">{html.escape(m["name"])}</span><div class="school">2024 · {html.escape(m["college"])} · {m["position"]}</div><div class="vitals"><div><small>HEIGHT</small><strong>{m["height"]}</strong></div><div><small>WEIGHT</small><strong>{m["weight_lb"]} lb</strong></div><div><small>BENCH · 225 LB</small><strong>{m["bench_reps_225lb"]} reps</strong></div><div><small>40 YARD</small><strong>{timing}</strong></div></div></div>'
      media=f'<div class="motion scout" hidden><div class="scout-head">{player("57172",frazier,"Zach Frazier in West Virginia jersey","teal")}{player("57194",beebe,"Cooper Beebe in Kansas State jersey","gold")}</div><p class="compare-context">Movement ranks · 11 observed 2024 IOL prospects · 1 = largest measurement</p><div class="compare-axis"><span>Greater magnitude ← less</span><span></span><span>Less → greater magnitude</span></div>'+''.join(charts)+'<p class="compare-note">Bars depict the midpoint percentile; displayed ranks are its largest-first equivalent with ties averaged. 1 does not mean best. The reference group is the 11 measured peers, not all 2024 IOL. Two Drop recordings; one Wave and one Mirror per player. Traditional test metadata is supplemental, not used to recalculate tracking results. Frazier’s 40 time is from his pro day, not the Combine.</p></div>'
    
    
     return f'<figure id="{fid}"><header><span>{fid}</span><strong>{html.escape(title)}</strong></header>{comparison}{controls}{media}{still}<figcaption>{html.escape(caption)}</figcaption></figure>'
    def render(md, technical=False):
     out=[]; lst=None; sections=0; nav=[]
     for line in md.splitlines():
      line=line.strip()
      typ='ul' if line.startswith('- ') else 'ol' if re.match(r'\d+\. ',line) else None
      if typ!=lst:
       if lst: out.append(f'</{lst}>')
       if typ: out.append(f'<{typ}>')
       lst=typ
      if not line: continue
      if typ: out.append('<li>'+fmt(re.sub(r'^(- |\d+\. )','',line))+'</li>'); continue
      if line.startswith('# '): continue
      if line=="## "+subtitle: continue
      if line.startswith('## '):
       sections+=1
       label=line[3:]
       if not technical:
        sid=f'chapter-{sections}'
        if sections>1: out.append('</section>')
        out.append(f'<section id="{sid}"><h2>{fmt(label)}</h2>')
        nav.append((sid,label.split(' | ',1)[-1]))
       else: out.append(f'<h2>{fmt(label)}</h2>')
      elif line.startswith('### '): out.append('<h3>'+fmt(line[4:])+'</h3>')
      elif re.fullmatch(r'\[\[F\d\d\]\]',line): out.append(figure(line[2:-2]))
      else: out.append('<p>'+fmt(line)+'</p>')
     if lst: out.append(f'</{lst}>')
     if sections and not technical: out.append('</section>')
     return '\n'.join(out),nav
    narrative=(assets/'text'/'narrative.md').read_text(encoding='utf-8')
    title,subtitle=narrative.splitlines()[0][2:],narrative.splitlines()[1][3:]
    body,nav=render(narrative)
    tech,_=render((assets/'text'/'technical_notes.md').read_text(encoding='utf-8'),True)
    tech += '<p>F05 conventional metadata sources: <a href="https://www.nfl.com/draft/tracker/2024/rounds/2">NFL draft tracker, Frazier</a> · <a href="https://www.nfl.com/draft/tracker/2024/rounds/3">NFL draft tracker, Beebe</a> · <a href="https://sports.yahoo.com/pittsburgh-steelers-pick-west-virginia-003542017.html">USA TODAY, Frazier Combine and pro-day results</a> · <a href="https://draftscout.com/dsprofile.php?DraftYear=2024&amp;PlayerId=1047640">Draft Scout, Beebe testing</a>.</p>'
    
    tech += '<p>Drill background: <a href="https://www.behindthesteelcurtain.com/2014/2/21/5432788/2014-nfl-combine-offensive-position-drills-explained">Pass-set and older mirror drills (2014)</a> · <a href="https://www.therams.com/news/what-to-watch-for-at-the-nfl-scouting-combine">Rams Combine primer (2020)</a> · <a href="https://gophnx.com/cardinals/fran-duffys-position-by-position-nfl-scouting-combine-preview-offense/">Fran Duffy Wave description</a>.</p>'
    
    nav_html=''.join(f'<a href="#{sid}">{html.escape(label)}</a>' for sid,label in nav)
    # The original F03 is a supporting graphic, not an additional numbered main-story figure.
    original=data(assets/'figures'/'F03_V1_source_plot.png','image/png')
    supp=f'<details class="support"><summary>Original F03 scientific graphic and feature examples (V1)</summary><img src="{original}" alt="V1 original full Combine movement measurement graphic with feature examples"><p>Archived original, retained unchanged for comparison; not an eighth main-story figure.</p></details>'
    css = '''
:root{--ink:#182b38;--muted:#526572;--accent:#0e7776;--line:#dce5e7;--paper:#fff;--bg:#f4f7f7}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-size:18px;line-height:1.64}
main{max-width:1160px;margin:0 auto;padding:48px 48px 72px;background:var(--paper)}
.hero{max-width:900px;margin:0 auto 26px;padding-bottom:24px;border-bottom:1px solid var(--line)}.eyebrow{font-size:13px;font-weight:750;letter-spacing:.08em;color:var(--accent);text-transform:uppercase}.hero h1{font-family:Georgia,serif;font-size:clamp(35px,6vw,64px);letter-spacing:-.045em;line-height:1.08;margin:14px 0 14px}.sub{font-size:clamp(19px,3vw,30px);line-height:1.3;color:var(--muted);margin:0}.status{font-size:14px;color:var(--muted);margin:15px 0 0}
nav{max-width:900px;margin:0 auto 28px;display:flex;flex-wrap:wrap;gap:8px 20px;font-size:14px;line-height:1.5}nav a{color:var(--accent);text-decoration:underline;text-underline-offset:3px}
p,ul,ol,h2,h3{max-width:840px;margin-left:auto;margin-right:auto}p{margin-top:0;margin-bottom:20px}ul,ol{padding-left:29px;margin-top:0;margin-bottom:22px}li{padding-left:4px;margin:8px 0}section{margin-top:56px;scroll-margin-top:22px}h2{border-top:2px solid var(--line);padding-top:28px;font-size:clamp(24px,4vw,35px);line-height:1.2;margin-bottom:22px;letter-spacing:-.02em}h3{font-size:25px;line-height:1.25;color:var(--accent);margin-top:32px}
figure{margin:28px 0 32px;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff;break-inside:avoid}figure header{display:flex;align-items:center;gap:12px;font-size:17px;line-height:1.3;padding:15px 18px;border-bottom:1px solid var(--line)}figure header span{font-size:12px;letter-spacing:.05em;color:#fff;background:var(--accent);border-radius:4px;padding:5px 8px;font-weight:750;flex-shrink:0}img,video{width:100%;display:block;height:auto}video{background:#fff}.switch{padding:10px 15px;display:flex;flex-wrap:wrap;gap:8px;border-bottom:1px solid var(--line)}button{font:inherit;font-size:14px;border:1px solid #b6c7c9;background:white;border-radius:5px;padding:8px 13px;color:var(--ink);cursor:pointer}button[aria-pressed=true]{background:var(--accent);color:white;border-color:var(--accent)}button:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #ad7b36;outline-offset:2px}figcaption{font-size:14px;color:var(--muted);line-height:1.5;background:#f6f9f9;padding:12px 18px}
.appendix{max-width:100%;border-top:2px solid var(--line);margin:46px 0 0;padding:23px 0 0}.appendix summary,.support summary{cursor:pointer;font-weight:700;color:var(--accent)}.appendix h2{font-size:24px}.appendix p{font-size:15px;line-height:1.55}.support{margin:20px 0}.support img{margin-top:15px;border:1px solid var(--line)}footer{margin-top:32px;color:var(--muted);font-size:13px;text-align:center}
 .duration,.players{display:grid;grid-template-columns:1fr 1fr;text-align:center;gap:12px;padding:12px 18px;background:#f4f7f7}.duration small,.players small{display:block;color:var(--muted);font-size:12px}.scout{padding:18px 24px 10px}.players{border-radius:6px;background:#eff5f5;margin-bottom:20px}.players strong{font-size:clamp(15px,3vw,24px)}.a{color:#087d7c}.b{color:#a36520}.scale{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin:0 68px}.trait{padding:13px 0;border-bottom:1px solid var(--line)}.trait-label{text-align:center;font-weight:650;font-size:15px}.trait-label small{font-weight:400;color:var(--muted)}.trait-line{display:grid;grid-template-columns:58px 1fr 58px;gap:10px;align-items:center;text-align:center}.track{position:relative;height:24px;background:linear-gradient(to right,#dce5e7,#dce5e7) center/100% 2px no-repeat}.track i{position:absolute;top:11px;height:3px;background:#84999e}.dot{display:block;width:13px;height:13px;border:2px solid white;position:absolute;top:6px;transform:translateX(-50%);background:currentColor;border-radius:50%;box-shadow:0 0 0 1px currentColor}.dot.b{border-radius:1px;top:6px;transform:translateX(-50%) rotate(45deg)}.scout-note{margin:14px 0 0;font-size:13px;color:var(--muted)} .scout{background:#172b35;color:#f4fbfa;padding:24px;border-radius:0}.scout-head{display:grid;grid-template-columns:1fr 1fr;gap:16px}.player{border:1px solid #4c6672;border-radius:10px;background:#203b47;text-align:center;padding:12px 10px 14px;overflow:hidden}.portrait-frame{border:1px solid #59717b;border-radius:7px;background:#142a35;overflow:hidden;margin:0 auto 10px;min-height:110px}.school{font-size:13px;color:#c1d1d6;margin:5px 0 10px}.vitals{display:grid;grid-template-columns:1fr 1fr;gap:7px}.vitals>div{padding:8px 4px;border:1px solid #4b6270;border-radius:4px;background:#192f3a}.vitals small{display:block;font-size:10px;color:#c1d1d6;line-height:1.2}.vitals strong{display:block;color:white;font-size:15px;line-height:1.3;margin-top:3px}.vitals strong small{display:inline;font-size:10px}@media(max-width:650px){.vitals{grid-template-columns:1fr}.vitals>div{padding:5px 3px}.vitals strong{font-size:13px}.school{font-size:11px}}.portrait{width:min(100%,230px);height:clamp(105px,18vw,170px);object-fit:contain;object-position:center bottom;margin:0 auto;}.player-name{display:block;font-size:clamp(17px,3vw,28px);font-weight:800;line-height:1.1}.teal{color:#83d7c8}.gold{color:#f3c77f}.player small{font-size:12px;color:#c1d1d6}.compare-context{text-align:center;font-size:13px;color:#cfdfdf;margin:14px auto}.compare-row,.compare-axis{display:grid;grid-template-columns:minmax(0,1fr) minmax(95px,.66fr) minmax(0,1fr);gap:12px;align-items:center}.compare-row{padding:15px 0;border-top:1px solid #38505b}.compare-axis{font-size:11px;color:#beced3;text-align:center;margin-bottom:7px}.compare-numbers{display:flex;justify-content:space-between;gap:4px;align-items:baseline;margin-bottom:6px}.compare-stat.left .compare-numbers{flex-direction:row-reverse}.compare-numbers strong{font-size:clamp(16px,3vw,24px);line-height:1.1;color:white}.compare-numbers span{font-size:12px;color:#c4d7de}.metric-title{text-align:center;font-size:14px;line-height:1.15}.metric-title small{display:block;color:#c4d7de;margin-top:5px;font-size:12px}.bar-bg{height:14px;border-radius:2px;background:#344d58;display:flex;overflow:hidden}.left .bar-bg{justify-content:flex-end}.left .bar-fill{background:#56b9aa}.right .bar-fill{background:#d8a557}.compare-note{font-size:12px;color:#c1d1d6;margin:12px 0 0;line-height:1.5}@media(max-width:650px){.scout{padding:14px 10px}.compare-row,.compare-axis{grid-template-columns:minmax(0,1fr) 84px minmax(0,1fr);gap:6px}.compare-numbers{flex-wrap:wrap}.compare-numbers span{font-size:10px}.metric-title{font-size:12px}.compare-axis{font-size:9px}}[hidden]{display:none!important}@media(max-width:650px){body{font-size:16px}main{padding:26px 16px 40px}figure{margin:23px -5px}figure header{padding:12px;font-size:15px}figcaption{padding:10px 12px;font-size:13px}section{margin-top:40px}nav{gap:7px 14px}}
@media print{body{background:white;font-size:11pt}main{max-width:none;padding:0}.switch,.motion,nav,.appendix,footer{display:none!important}.still[hidden]{display:block!important}.hero h1{font-size:48pt}figure{break-inside:avoid}}
'''
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title.split(":",1)[0])} — V3 submission mockup</title><style>{css}</style></head><body><main><header class="hero"><div class="eyebrow">NFL Big Data Bowl 2027 · Combine analytics</div><h1>{html.escape(title)}</h1><p class="sub">{html.escape(subtitle)}</p><p class="status">V3 working submission · Pre-competition review · Private review</p></header><nav aria-label="Story chapters">{nav_html}</nav><article>{body}</article><details class="appendix"><summary>Technical evidence, methods and claim boundaries</summary>{tech}{supp}</details><footer>Review draft · Existing scientific findings preserved · APP is a proposed test</footer></main><script>
document.querySelectorAll('.switch button').forEach(button=>button.addEventListener('click',()=>{{const fig=button.closest('figure');const still=fig.querySelector('.still');const motion=fig.querySelector('.motion');const showVideo=button.dataset.view==='motion';still.hidden=showVideo;motion.hidden=!showVideo;if(!showVideo)motion.querySelector('video')?.pause();fig.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));}}));
</script></body></html>'''
    return page
