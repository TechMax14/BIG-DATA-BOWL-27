"""Step 12: locally verified, read-only upstream replay and approved publication assembly."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,json,shutil
from html.parser import HTMLParser
import pandas as pd
from src.analysis.positional_demand_stages import verify_inputs, verify_hashes, BASE, CACHE, ROBUST, V1, SUBDIR as POS_DIR, MANIFEST as POS_MANIFEST
from src.analysis.publication_robustness import STD
from src.analysis.window_sensitivity_v3 import replay_windows, compare_approved
from src.submission.v3_renderer import render_v3
from src.features.nfl.stages import _source_signature

ASSETS=Path(__file__).parent/'v3_assets'
IMAGES=Path(__file__).parents[1]/'img'
WINDOW_DIR='analysis/window_sensitivity_v3'
SUBMISSION_DIR='submission/v3'
WINDOW_MANIFEST='window_sensitivity_manifest_12.json'
PUBLICATION_MANIFEST='submission_manifest_12.json'
APPROVED_HTML='ad003ac72450f2d5007209c39517d3f73932a1a23ca12ca0088440df52d07597'
PUBLISH_NAME='Big_Uglies_V3_Submission_Mockup.html'
WINDOW_FILES=('window_cells.csv','window_contrasts.csv','window_diagnostics.csv','window_coverage.csv')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def fail(message):raise ValueError(message)

def verify_assets():
    if sha(ASSETS/'asset_manifest.json')!='229a43977be120b38a29f561d5aa041e71a70b41c3d000f887037e368c7d477d':fail('Approved V3 asset seal changed; use a new publication revision.')
    seal=read_json(ASSETS/'asset_manifest.json')
    verify_hashes(ASSETS,seal['asset_sha256'],'V3 approved assets')
    verify_hashes(IMAGES,seal['portrait_sha256'],'V3 portraits')
    return seal

def verify_baseline(data_dir,output_dir):
    seal=verify_assets()
    approved=read_json(ASSETS/'evidence/audit_manifest.json')
    if approved['status']!='PASS':fail('Missing approved window audit.')
    pos=output_dir/POS_DIR/POS_MANIFEST
    if sha(pos)!=approved['manifest_11b_sha256']:fail('11B manifest differs from the approved V3 source; stop for review.')
    m=read_json(pos)
    if m.get('stage')!='11B' or m.get('passed') is not True or m.get('tracking_rescan') is not False or m.get('outcome_model_fit') is not False:fail('11B status invalid.')
    current=verify_inputs(data_dir,output_dir)
    for k,v in current.items():
        if m.get(k)!=v:fail(f'11B source lineage differs: {k}')
    verify_hashes(pos.parent,m['output_sha256'],'11B outputs')
    for rel,k in ((BASE,'cache_sha256'),(CACHE,'cache_manifest_sha256'),(ROBUST,'manifest_09f_sha256')):
        if current['source_sha256'][rel]!=approved[k]:fail(f'Approved V3 source differs: {rel}')
    print('[PASS] Frozen V1/09F, 11B, cache, and raw source signatures; approved V3 assets.')
    return dict(current,manifest_11b_sha256=sha(pos),asset_manifest_sha256=sha(ASSETS/'asset_manifest.json'))

def check_unchanged(data_dir,output_dir,before):
    verify_hashes(output_dir,before['source_sha256'],'Frozen source')
    if sha(output_dir/POS_DIR/POS_MANIFEST)!=before['manifest_11b_sha256'] or _source_signature(data_dir)!=before['tracking_source_signature'] or sha(data_dir/'player_play.csv')!=before['raw_player_play_sha256']:fail('Source changed during stage.')
    if sha(ASSETS/'asset_manifest.json')!=before['asset_manifest_sha256']:fail('Asset manifest changed.')
    verify_assets()
    pos=output_dir/POS_DIR/POS_MANIFEST
    verify_hashes(pos.parent,read_json(pos)['output_sha256'],'11B outputs')

def output_hashes(folder):
    return {p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}

def dest(output_dir,folder,relative,manifest,stage,before,extra=None):
    expected=output_dir/relative
    if folder.resolve()!=expected.resolve() or any(p.is_symlink() for p in [expected,expected.parent]):fail('Unsafe output destination.')
    if folder.exists() and any(folder.iterdir()):
        m=read_json(folder/manifest)
        if m.get('stage')!=stage or m.get('passed') is not True or m.get('source')!=before or (extra and any(m.get(k)!=v for k,v in extra.items())):fail('Existing stage output differs; preserve it and review.')
        if any(p.is_symlink() for p in folder.rglob('*')):fail('Unsafe output symlink.')
        verify_hashes(folder,m['output_sha256'],'Existing stage')
        if set(output_hashes(folder))!=set(m['output_sha256'])|{manifest}:fail('Unexpected existing stage files.')
        return False
    return True

def publish(folder,build):
    # Build in a sibling directory; leave original/protected folders untouched on failure.
    folder.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder.parent,prefix='.v3-build-') as tmp:
        temp=Path(tmp)/'ready';temp.mkdir()
        build(temp)
        if folder.exists():folder.rmdir()
        temp.rename(folder)

def write_json(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')

def run_window(data_dir,output_dir,folder):
    before=verify_baseline(data_dir,output_dir)
    if not dest(output_dir,folder,WINDOW_DIR,WINDOW_MANIFEST,'12A',before):
        print('PASS: Step 12A existing window audit verified; no refit.');return True
    def build(temp):
        d=pd.read_csv(output_dir/BASE,low_memory=False)
        ref=pd.read_csv(output_dir/STD)
        contrast=pd.read_csv((output_dir/ROBUST).parent/'F02_robustness_contrasts.csv')
        tables=replay_windows(d,ref,contrast);compare_approved(tables,ASSETS/'evidence')
        for name,t in tables.items():t.to_csv(temp/name,index=False)
        check_unchanged(data_dir,output_dir,before)
        write_json(temp/WINDOW_MANIFEST,dict(stage='12A',passed=True,source=before,output_sha256=output_hashes(temp),raw_tracking_scanned=False,primary_model_changed=False,replayed_models=4,conditional_intervals_not_paired=True))
        print(tables['window_contrasts.csv'][['model','opportunities','joint_profile_spread_pp','ci_lower_pp','ci_upper_pp']].to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    publish(folder,build);print('PASS: Step 12A approved window sensitivity reproduced.');return True

class ArticleCheck(HTMLParser):
    def __init__(self):super().__init__();self.figs=[];self.videos=0;self.portraits=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='figure':self.figs.append(a['id'])
        if tag=='video':self.videos+=1
        if tag=='img' and a.get('class')=='portrait':self.portraits+=1

def run_submission_v3(data_dir,output_dir,folder):
    before=verify_baseline(data_dir,output_dir)
    win=output_dir/WINDOW_DIR;wm=read_json(win/WINDOW_MANIFEST)
    if wm.get('stage')!='12A' or wm.get('passed') is not True or wm.get('source')!=before:fail('Run --stage window-sensitivity-v3 first.')
    verify_hashes(win,wm['output_sha256'],'12A replay')
    compare_approved({name:pd.read_csv(win/name) for name in WINDOW_FILES},ASSETS/'evidence')
    wh=sha(win/WINDOW_MANIFEST)
    if not dest(output_dir,folder,SUBMISSION_DIR,PUBLICATION_MANIFEST,'12B',before,{'window_manifest_sha256':wh}):
        print('PASS: Step 12B existing V3 publication verified.');return True
    def build(temp):
        page=render_v3(ASSETS,IMAGES)
        if hashlib.sha256(page.encode('utf-8')).hexdigest()!=APPROVED_HTML:fail('V3 renderer differs from approved HTML.')
        c=ArticleCheck();c.feed(page)
        if c.figs!=[f'F{i:02}' for i in range(1,8)] or c.videos!=2 or c.portraits!=2:fail('V3 figure/media inventory changed.')
        (temp/PUBLISH_NAME).write_bytes(page.encode('utf-8'))
        # Portable prose and static fallback links; HTML remains the approval artifact.
        text=(ASSETS/'text/narrative.md').read_text(encoding='utf-8')
        pngs={x.name[:3]:x.name for x in (ASSETS/'figures').glob('F??_*.png') if 'poster' not in x.name and 'replay_start' not in x.name and 'source_plot' not in x.name}
        for i in range(1,8):
            fid=f'F{i:02}'
            link=f'![{fid}](figures/{pngs[fid]})'
            if fid=='F01':link+='\n\n[Replay](media/F01_Joe_Alt_replay.mp4)'
            if fid=='F07':link+='\n\n[Concept animation](media/F07_APP_position_demo.mp4)'
            text=text.replace('[['+fid+']]',link)
        (temp/'Big_Uglies_V3_Submission.md').write_text(text,encoding='utf-8')
        for name in ('figures','media','text','evidence'):
            shutil.copytree(ASSETS/name,temp/name)
        for name in WINDOW_FILES:shutil.copyfile(win/name,temp/'evidence'/('replayed_'+name))
        (temp/'figure_inventory.csv').write_text('figure_id,role\nF01,observed replay\nF02,joint pressure model\nF03,Combine measurement\nF04,translation and prediction\nF05,scouting comparison\nF06,positional evidence\nF07,untested APP proposal\n',encoding='utf-8')
        check_unchanged(data_dir,output_dir,before)
        if sha(win/WINDOW_MANIFEST)!=wh:fail('Window replay manifest changed.')
        verify_hashes(win,wm['output_sha256'],'12A replay')
        write_json(temp/PUBLICATION_MANIFEST,dict(stage='12B',passed=True,source=before,window_manifest_sha256=wh,output_sha256=output_hashes(temp),approved_html_sha256=APPROVED_HTML,main_figure_order=c.figs,raw_tracking_scanned=False,original_figures_modified=False,proposal_empirically_validated=False,competition_format_reviewed=False,portrait_rights_reviewed=False))
    publish(folder,build)
    print('[PASS] Seven approved figures, two animations, two portrait assets; V3 HTML byte-identical.')
    print(f'Exports: {folder}\nPASS: Step 12B approved V3 publication assembly.');return True
