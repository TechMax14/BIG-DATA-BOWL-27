"""Supplemental 08D: inventory actual multi-player context for the approved F01 pair.

No protection-scheme labels are inferred. Preserve missing tracking and report
coverage separately from observations; do not change any original analysis.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import NFL_TIME_TOLERANCE, PLAYER_PLAY_KEYS
from src.analysis.direct_effectiveness_stages import versions, write_stage
from src.data_validation import require_unique_keys
from src.features.combine.stages import sha256_file
from src.visualization.nfl_stages import _verified_case_inputs

MANIFEST = "protection_context_manifest.json"
TRACK_COLUMNS = ["game_id","play_id","nfl_id","time","x","y","event"]


def extract_pair(path, keys, usecols=None, chunksize=250_000):
    """Scan only one source file and retain only the approved game/play keys."""
    pieces=[]
    scanned=0
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        selected=chunk.loc[pd.MultiIndex.from_frame(chunk[["game_id","play_id"]]).isin(keys)]
        if not selected.empty:
            pieces.append(selected)
        scanned+=len(chunk)
        if scanned % 2_500_000 == 0:
            print(f"  {path.name}: scanned {scanned:,} rows",flush=True)
    if not pieces:
        raise ValueError(f"No approved plays found in {path.name}")
    return pd.concat(pieces,ignore_index=True)


def summarize_context(context, verified_paths, metadata, tracking):
    """Compare exact common-clock first-second coordinates for observed entities."""
    require_unique_keys(metadata,PLAYER_PLAY_KEYS,"Raw selected player-play metadata")
    outputs, players, summary = [], [], []
    for row in context.itertuples(index=False):
        side=row.side
        meta=metadata.loc[metadata.game_id.eq(row.game_id)&metadata.play_id.eq(row.play_id)].copy()
        tr=tracking.loc[tracking.game_id.eq(row.game_id)&tracking.play_id.eq(row.play_id)].copy()
        if len(meta.loc[meta.nfl_id.eq(row.nfl_id)])!=1:
            raise ValueError("Focal player not found in raw player-play metadata.")
        focal=meta.loc[meta.nfl_id.eq(row.nfl_id)].iloc[0]
        if focal.team_abbr!=row.team_abbr or focal.lined_up_position!=row.lined_up_position:
            raise ValueError("Raw focal player metadata differs from approved case.")
        tr["relative_time_s"]=(pd.to_datetime(tr.time,format="mixed")-pd.Timestamp(row.snap_time)).dt.total_seconds()
        tr=tr.loc[tr.relative_time_s.between(-NFL_TIME_TOLERANCE,1+NFL_TIME_TOLERANCE)].copy()
        unknown=int(tr.nfl_id.isna().sum())
        observed=tr.loc[tr.nfl_id.notna()].copy()
        require_unique_keys(observed,PLAYER_PLAY_KEYS+["relative_time_s"],"Selected raw tracking")
        direction={"left":-1,"right":1}.get(str(row.play_direction).strip().lower())
        if direction is None:
            raise ValueError("Unknown approved play direction.")
        tr["lateral_from_focal_snap_yd"]=direction*(tr.y-row.snap_y)
        tr["retreat_from_focal_snap_yd"]=-direction*(tr.x-row.snap_x)
        tr=tr.merge(meta[["nfl_id","team_abbr","lined_up_position"]],on="nfl_id",how="left",validate="many_to_one")
        tr["side"]=side
        tr["is_focal"]=tr.nfl_id.eq(row.nfl_id)
        # The actual observed focal path must replay exactly, including signed axes.
        ref=verified_paths.loc[verified_paths.side.eq(side)].sort_values("relative_time_s")
        act=tr.loc[tr.is_focal].sort_values("relative_time_s")
        if len(act)!=11 or len(ref)!=11 or not np.allclose(act.relative_time_s,ref.relative_time_s,atol=NFL_TIME_TOLERANCE,rtol=0):
            raise ValueError("Focal tracking windows do not match 08B.")
        if not np.allclose(act[["lateral_from_focal_snap_yd","retreat_from_focal_snap_yd"]],
                           ref[["lateral_displacement","retreat_depth"]],atol=1e-5,rtol=1e-7):
            raise ValueError("Focal tracking coordinates do not match 08B.")
        outputs.append(tr)
        observed_ids=set(observed.nfl_id.dropna())
        ids=sorted(set(meta.nfl_id.dropna())|observed_ids)
        rows=[]
        for pid in ids:
            mt=meta.loc[meta.nfl_id.eq(pid)]
            g=tr.loc[tr.nfl_id.eq(pid)].sort_values("relative_time_s")
            info=mt.iloc[0] if not mt.empty else {}
            aligned=info.get("lined_up_position",None)
            team=info.get("team_abbr",None)
            complete=(len(g)==11 and np.allclose(g.relative_time_s,np.arange(11)/10,
                        atol=NFL_TIME_TOLERANCE,rtol=0) and np.isfinite(g[["x","y"]]).all(axis=None))
            def val(col,idx):
                return float(g.iloc[idx][col]) if complete else np.nan
            lat0=val("lateral_from_focal_snap_yd",0)
            dep0=val("retreat_from_focal_snap_yd",0)
            rows.append(dict(game_id=int(row.game_id),play_id=int(row.play_id),side=side,nfl_id=int(pid),
                team_abbr=team,lined_up_position=aligned,is_focal=pid==row.nfl_id,
                offensive_ol=bool(pd.notna(team) and pd.notna(aligned) and team==row.team_abbr and aligned in ("C","G","T")),
                metadata_present=not mt.empty,tracking_frames_0to1s=len(g),complete_window=bool(complete),
                snap_lateral_from_focal_yd=lat0,snap_retreat_from_focal_yd=dep0,
                lateral_displacement_1s_yd=val("lateral_from_focal_snap_yd",-1)-lat0,
                retreat_depth_1s_yd=val("retreat_from_focal_snap_yd",-1)-dep0))
        p=pd.DataFrame(rows)
        players.append(p)
        ol=p.loc[p.offensive_ol]
        summary.append(dict(side=side,game_id=int(row.game_id),play_id=int(row.play_id),
            metadata_players=int(p.metadata_present.sum()),tracked_player_ids=len(observed_ids),
            complete_tracked_players=int(p.complete_window.sum()),offensive_ol_metadata=len(ol),
            offensive_ol_complete=int(ol.complete_window.sum()),
            other_offensive_ol_complete=int((ol.complete_window&~ol.is_focal).sum()),
            unassigned_tracking_rows=unknown,protection_scheme_label_available=False))
    return pd.DataFrame(summary),pd.concat(players,ignore_index=True),pd.concat(outputs,ignore_index=True)


def run_protection_context(data_dir,output_dir,folder):
    """Independent supplemental audit; does not overwrite selected cases or figures."""
    path=folder/MANIFEST
    if path.is_symlink():
        raise ValueError("Refusing to write through symlink.")
    path.write_text('{"passed": false, "stage": "08D"}\n',encoding="utf-8")
    _,ctx,verified,lineage=_verified_case_inputs(data_dir,output_dir)
    keys=pd.MultiIndex.from_frame(ctx[["game_id","play_id"]])
    season=int(ctx.season.iloc[0])
    sources=[data_dir/"player_play.csv",data_dir/f"game_tracking_{season}.csv"]
    def signature(p):
        s=p.stat()
        return {"size_bytes":s.st_size,"mtime_ns":s.st_mtime_ns}
    before={p.name:signature(p) for p in sources}
    print("[PASS] Approved F01 case and 08B paths verified.")
    meta=extract_pair(sources[0],keys)
    raw=extract_pair(sources[1],keys,usecols=TRACK_COLUMNS)
    coverage,participants,frames=summarize_context(ctx,verified,meta,raw)
    print("\nTRACKING COVERAGE — selected pair only")
    print(coverage.to_string(index=False))
    focus=participants.loc[participants.offensive_ol]
    columns=["side","nfl_id","lined_up_position","is_focal","tracking_frames_0to1s","complete_window",
             "lateral_displacement_1s_yd","retreat_depth_1s_yd"]
    print("\nOFFENSIVE-LINE PARTICIPANTS")
    print(focus[columns].round(3).to_string(index=False))
    if (coverage.other_offensive_ol_complete==0).any():
        print("At least one play has no other complete offensive-line tracking; coordinated line movement cannot be reconstructed for that play.")
    else:
        print("Neighboring offensive lineman tracking is available. Coordinated movement can be inspected; assignments are still unknown.")
    if any(signature(p)!=before[p.name] for p in sources) or any(sha256_file(output_dir/k)!=v for k,v in lineage.items()):
        raise ValueError("Source changed during context extraction.")
    tables={"protection_context_coverage.csv":coverage,"protection_context_participants.csv":participants,
            "protection_context_player_play.csv":meta,"protection_context_tracking_frames.csv":frames}
    manifest={"passed":True,"stage":"08D","versions":versions(),"source_lineage":lineage,
              "raw_source_signatures":before,"limitations":"Selected descriptive case only; no reliable protection-scheme labels. Tracking absence is not absence on the field. No assignment, contact, technique, defender responsibility or causal inference. Original outputs unchanged."}
    write_stage(folder,tables,{},MANIFEST,manifest)
    print(f"\nExports: {folder}\nPASS: Step 08D protection-context coverage audit (not a scheme classification).")
    return True
