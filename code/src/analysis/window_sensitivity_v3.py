"""Replay the approved bounded comparison using the frozen movement features only."""
import numpy as np
import pandas as pd
from config import PLAYER_PLAY_KEYS, WINDOW_ANCHORS
from src.analysis.nfl_joint import prepare_primary, prepare_joint
from src.analysis.publication_robustness import estimate, CORE, verify_replay

def require(condition, message):
    if not condition:
        raise ValueError(message)

def replay_windows(d, primary_reference, contrast_reference):
    require(len(d)==47877 and not d.duplicated(PLAYER_PLAY_KEYS).any(), 'Movement population or keys changed.')
    require(set(d.pressure_flag)=={0,1}, 'Unexpected pressure labels.')
    for w in (1,2):
        for suffix in ('window_valid','pre_pressure_valid'):
            require(set(d[f'nfl_{w}s_{suffix}'].unique())<={True,False}, 'Invalid movement flags.')
        valid=d[f'nfl_{w}s_pre_pressure_valid']
        require(d.loc[valid,f'nfl_{w}s_window_valid'].all(), 'Invalid window.')
        require(d.loc[valid & d.pressure_flag.eq(1),'time_to_pressure_allowed'].gt(w).all(), 'Pressure not after window.')
    one=prepare_primary(d)
    two=d.loc[d.nfl_2s_pre_pressure_valid].copy()
    observed=(len(one),int(one.pressure_flag.sum()),one.nfl_id.nunique(),one.game_id.nunique(),len(two),int(two.pressure_flag.sum()))
    keys=['primary_1s_opportunities','primary_1s_pressures','primary_1s_players','primary_1s_games','secondary_2s_opportunities','secondary_2s_pressures']
    require(observed==tuple(WINDOW_ANCHORS[k] for k in keys),'Movement population anchors changed.')
    require(two.nfl_1s_pre_pressure_valid.all(),'Two-second population is not nested.')
    full=prepare_joint(one)
    common=full.loc[full.nfl_2s_pre_pressure_valid].copy()
    def rebinned(w):
        subset=common.copy()
        for f in ('depth_gain','lateral_p90_abs_velocity','lateral_travel'):
            subset[f'nfl_1s_{f}']=subset[f'nfl_{w}s_{f}']
        z=prepare_joint(subset)
        z['formation_model']=common['formation_model']
        return z
    cases=[('1s full | frozen primary',full),('1s common | original bins',common),('1s common | re-binned',rebinned(1)),('2s common | re-binned',rebinned(2))]
    tables=[];contrasts=[];diagnostics=[]
    for name,pop in cases:
        t,c,diag=estimate(pop,name,CORE)
        require(c['all_cells_sufficient_support'],f'Insufficient support: {name}')
        if name==cases[0][0]:
            verify_replay(t,primary_reference)
            ref=contrast_reference.iloc[0]
            for f in ('joint_profile_spread_pp','ci_lower_pp','ci_upper_pp'):
                require(np.isclose(c[f],ref[f],rtol=0,atol=1e-6),f'09F replay mismatch: {f}')
        tables.append(t);contrasts.append(c);diagnostics.append(diag)
    rows=[]
    for w in (1,2):
        for pos in ('ALL','C','G','T'):
            pop=d if pos=='ALL' else d.loc[d.lined_up_position.eq(pos)]
            valid=pop[f'nfl_{w}s_window_valid'];primary=pop[f'nfl_{w}s_pre_pressure_valid']
            rows.append(dict(window_s=w,position=pos,eligible=len(pop),valid_window=int(valid.sum()),pre_pressure=int(primary.sum()),coverage_pct=100*primary.mean(),pressures=int(pop.loc[primary,'pressure_flag'].sum()),players=pop.loc[primary,'nfl_id'].nunique(),games=pop.loc[primary,'game_id'].nunique()))
    return {'window_cells.csv':pd.concat(tables,ignore_index=True),'window_contrasts.csv':pd.DataFrame(contrasts),'window_diagnostics.csv':pd.DataFrame(diagnostics),'window_coverage.csv':pd.DataFrame(rows)}

def compare_approved(tables, evidence):
    """Compare all scientific estimates and support, not environment-dependent diagnostic iteration details."""
    for name, frame in tables.items():
        reference=pd.read_csv(evidence/name)
        if name=='window_diagnostics.csv':
            require(frame.model.tolist()==reference.model.tolist(),'Window diagnostic model order differs.')
            require(np.isfinite(frame.select_dtypes('number')).all().all(),'Non-finite diagnostics.')
            continue
        require(list(frame.columns)==list(reference.columns) and len(frame)==len(reference),f'Schema changed: {name}')
        for field in frame.columns:
            a,b=frame[field],reference[field]
            if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
                require(np.allclose(a,b,rtol=0,atol=1e-6,equal_nan=True),f'Approved window replay changed: {name}/{field}')
            else:
                require(a.astype(str).tolist()==b.astype(str).tolist(),f'Approved window replay changed: {name}/{field}')
