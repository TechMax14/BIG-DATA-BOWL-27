"""Combine predictor inventory and conventional measurement preparation.

Source: 10_predictive_evaluation.ipynb, Cells 1–2. Only the verified
source columns carry over; no heuristic discovery of post-draft fields.
"""
import numpy as np
import pandas as pd
from config import (PREDICTIVE_TRADITIONAL_MAP, PREDICTIVE_FORBIDDEN,
                    INTEGRATION_FEATURE_GROUPS, DIRECT_PRIMARY_TARGETS)
from src.data_validation import require_unique_keys

MOVEMENT_FEATURES = [f for fs in INTEGRATION_FEATURE_GROUPS.values() for f in fs]
PHYSICAL_FEATURES = ["traditional_"+family for _,family,group in PREDICTIVE_TRADITIONAL_MAP if group=="Physical"]
ATHLETIC_FEATURES = ["traditional_"+family for _,family,group in PREDICTIVE_TRADITIONAL_MAP if group=="Athletic testing"]
TRADITIONAL_FEATURES = PHYSICAL_FEATURES+ATHLETIC_FEATURES
POSITION_FEATURES = ["combine_position_group"]
PREDICTOR_BLOCKS = {
    "M0":[], "M1":POSITION_FEATURES+PHYSICAL_FEATURES,
    "M2":POSITION_FEATURES+TRADITIONAL_FEATURES,
    "M3":POSITION_FEATURES+PHYSICAL_FEATURES+MOVEMENT_FEATURES,
    "M4":POSITION_FEATURES+TRADITIONAL_FEATURES+MOVEMENT_FEATURES,
    "M5":POSITION_FEATURES+TRADITIONAL_FEATURES+MOVEMENT_FEATURES,
}


def build_predictive_inputs(handoff, raw_combine):
    handoff=handoff.copy()
    raw_combine=raw_combine.copy()
    handoff["nfl_id"]=pd.to_numeric(handoff["nfl_id"],errors="raise").astype("Int64")
    raw_combine["nfl_id"]=pd.to_numeric(raw_combine["nfl_id"],errors="raise").astype("Int64")
    require_unique_keys(handoff,["nfl_id"],"predictive handoff")
    cohort=raw_combine.loc[raw_combine["nfl_id"].isin(handoff["nfl_id"])].copy()
    require_unique_keys(cohort,["nfl_id"],"conventional Combine cohort")
    if set(cohort["nfl_id"])!=set(handoff["nfl_id"]):
        raise ValueError("Missing conventional Combine player records.")
    verify=handoff[["nfl_id","draft_year"]].merge(cohort[["nfl_id","draft_year","combine_position"]],on="nfl_id",validate="one_to_one")
    if not verify["draft_year_x"].eq(verify["draft_year_y"]).all() or not verify["combine_position"].eq("OL").all():
        raise ValueError("Conventional Combine source metadata mismatch.")
    if not handoff["combine_position_group"].eq(handoff["nfl_position"].map({"C":"IOL","G":"IOL","T":"T"})).all():
        raise ValueError("Pre-draft Combine position grouping mismatch.")
    if not np.isfinite(handoff[DIRECT_PRIMARY_TARGETS].to_numpy(dtype=float)).all():
        raise ValueError("Missing historical descriptive target in handoff.")
    traditional=cohort[["nfl_id"]].copy()
    mapping=[]; conversion=[]
    for source,family,group in PREDICTIVE_TRADITIONAL_MAP:
        predictor="traditional_"+family
        if source not in cohort:
            raise ValueError(f"Missing verified traditional source column: {source}")
        original=cohort[source]
        numeric=pd.to_numeric(original,errors="coerce")
        failed=original.notna() & numeric.isna()
        cleaned=numeric.replace([np.inf,-np.inf],np.nan)
        invalid=cleaned.lt(0) if family=="bench_press" else cleaned.le(0)
        cleaned=cleaned.mask(invalid)
        traditional[predictor]=cleaned
        mapping.append(dict(source_column=source,measurement_family=family,predictor=predictor,predictor_family=group))
        conversion.append(dict(predictor=predictor,source_column=source,raw_non_null=int(original.notna().sum()),
            conversion_failures=int(failed.sum()),invalid_numeric_values=int(invalid.sum()),
            valid_numeric_values=int(cleaned.notna().sum()),
            unparsed_examples=" | ".join(original.loc[failed].astype(str).unique()[:5]) or None))
    players=handoff.merge(traditional,on="nfl_id",how="left",validate="one_to_one").copy()
    for name,cols in [("physical_measurements_available",PHYSICAL_FEATURES),("athletic_tests_available",ATHLETIC_FEATURES),
                      ("movement_features_available",MOVEMENT_FEATURES)]:
        players[name]=players[cols].notna().sum(axis=1)
    for model,cols in PREDICTOR_BLOCKS.items():
        if len(cols)!=len(set(cols)) or not set(cols).issubset(players.columns) or set(cols).intersection(PREDICTIVE_FORBIDDEN):
            raise ValueError(f"Invalid predictor block: {model}")
    if not players["combine_position_group"].isin(["IOL","T"]).all():
        raise ValueError("Invalid predictive position group.")
    inventory=pd.DataFrame([dict(model_id=m,position_features=len(set(cols)&set(POSITION_FEATURES)),
        physical_features=len(set(cols)&set(PHYSICAL_FEATURES)),traditional_tests=len(set(cols)&set(ATHLETIC_FEATURES)),
        movement_features=len(set(cols)&set(MOVEMENT_FEATURES)),base_predictors=len(cols),position_interactions=m=="M5")
        for m,cols in PREDICTOR_BLOCKS.items()])
    readiness=[]
    for f in TRADITIONAL_FEATURES:
        v=players[f]
        readiness.append(dict(feature=f,predictor_family="Physical" if f in PHYSICAL_FEATURES else "Athletic testing",
            valid_players=int(v.notna().sum()),missing_players=int(v.isna().sum()),coverage_pct=100*v.notna().mean(),
            unique_values=v.nunique(),minimum=v.min(),median=v.median(),maximum=v.max(),std=v.std()))
    def coverage(col):
        result=players.groupby(col)[TRADITIONAL_FEATURES].agg(lambda v:100*v.notna().mean()).T.reset_index()
        result.columns=result.columns.astype(str)
        return result
    return {"predictive_integrated_players.csv":players,"traditional_measurement_mapping.csv":pd.DataFrame(mapping),
        "traditional_conversion_review.csv":pd.DataFrame(conversion),"predictor_block_inventory.csv":inventory,
        "traditional_feature_readiness.csv":pd.DataFrame(readiness),
        "traditional_year_coverage.csv":coverage("draft_year"),
        "traditional_position_coverage.csv":coverage("combine_position_group")}
