"""Player-level Combine-to-NFL associations, preserving the original rank and FDR methods.
Source: 09_combine_to_nfl_effectiveness.ipynb, Cells 2–3.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, t
from config import (INTEGRATION_FEATURE_GROUPS, DIRECT_NFL_TARGETS as NFL_TARGETS,
                    DIRECT_PRIMARY_TARGETS as PRIMARY_TARGETS,
                    DIRECT_READINESS_CONFIG as READINESS_CONFIG,
                    DIRECT_ASSOCIATION_CONFIG as ASSOCIATION_CONFIG)
from src.data_validation import require_unique_keys

COMBINE_FEATURES = [f for fs in INTEGRATION_FEATURE_GROUPS.values() for f in fs]
FEATURE_TO_DRILL = {f: drill for drill, fs in INTEGRATION_FEATURE_GROUPS.items() for f in fs}
PRIMARY_MODEL = "Year + Combine position adjusted"

def link_player_profiles(combine, targets, alignment):
    """Keep metadata position separate from retrospectively observed NFL alignment."""
    for table in (combine, targets, alignment):
        require_unique_keys(table, ["nfl_id"], "direct association player join")
        if set(table["nfl_id"]) != set(combine["nfl_id"]):
            raise ValueError("Direct association player membership mismatch.")
    linked = combine.merge(targets, on="nfl_id", validate="one_to_one").copy()
    for feature in COMBINE_FEATURES + NFL_TARGETS:
        linked[feature] = pd.to_numeric(linked[feature], errors="coerce").replace([np.inf,-np.inf],np.nan)
    linked["combine_position_group"] = linked["nfl_position"].map({"C":"IOL","G":"IOL","T":"T"})
    linked = linked.merge(alignment, on="nfl_id", validate="one_to_one").copy()
    if linked[["combine_position_group","nfl_alignment_group",*NFL_TARGETS]].isna().any().any():
        raise ValueError("Incomplete position or NFL target metadata.")
    if not linked["nfl_alignment_group"].isin(["IOL","T"]).all() or not linked["sufficient_support"].all():
        raise ValueError("Invalid actual NFL alignment or player opportunity support.")
    if not np.allclose(linked["movement_profile_balance_pp"],linked["favorable_rate_pct"]-linked["unfavorable_rate_pct"],atol=.001):
        raise ValueError("Inconsistent movement profile balance.")
    if not np.allclose(linked["pressure_over_expected_pp"],linked["pressure_rate_pct"]-linked["expected_pressure_pct"],atol=.001):
        raise ValueError("Inconsistent pressure over expected.")
    return linked


def build_readiness(linked):
    readiness = []
    coverage = []
    for feature in COMBINE_FEATURES:
        values = linked[feature].dropna()
        n = len(values)
        readiness.append(dict(drill=FEATURE_TO_DRILL[feature],feature=feature,valid_players=n,
            missing_players=len(linked)-n,coverage_pct=100*n/len(linked),unique_values=values.nunique(),
            median=values.median(),q25=values.quantile(.25),q75=values.quantile(.75),
            iqr=values.quantile(.75)-values.quantile(.25),minimum=values.min(),maximum=values.max(),
            eligible_overall=n/len(linked) >= READINESS_CONFIG["minimum_overall_coverage"] and
                values.nunique() >= READINESS_CONFIG["minimum_unique_values"]))
    for grouping in ["draft_year","nfl_position","combine_position_group","nfl_alignment_group"]:
        for group_name,group in linked.groupby(grouping):
            for feature in COMBINE_FEATURES:
                values=group[feature].dropna(); n=len(values)
                coverage.append(dict(grouping=grouping,group=str(group_name),drill=FEATURE_TO_DRILL[feature],
                    feature=feature,group_players=len(group),valid_players=n,coverage_pct=100*n/len(group),
                    median=values.median(),iqr=values.quantile(.75)-values.quantile(.25),
                    eligible_group=n >= READINESS_CONFIG["minimum_group_players"] and
                      n/len(group) >= READINESS_CONFIG["minimum_group_coverage"] and
                      values.nunique() >= READINESS_CONFIG["minimum_unique_values"]))
    readiness=pd.DataFrame(readiness)
    eligible=readiness.loc[readiness["eligible_overall"],"feature"].tolist()
    return readiness,pd.DataFrame(coverage),eligible


def calculate_association(
    data,
    feature,
    target,
    controls=None
):

    controls = controls or []

    columns = [feature, target] + controls

    sample = data[columns].dropna().copy()

    n = len(sample)

    result = {
        "players": n,
        "rho": np.nan,
        "p_value": np.nan,
        "control_df": 0
    }

    if n < ASSOCIATION_CONFIG["minimum_players"]:
        return result

    if (
        sample[feature].nunique() < 2
        or sample[target].nunique() < 2
    ):
        return result

    # Ordinary Spearman correlation
    if not controls:

        rho, p_value = spearmanr(
            sample[feature],
            sample[target]
        )

        result.update({
            "rho": float(rho),
            "p_value": float(p_value)
        })

        return result

    # Partial rank correlation:
    # rank both variables and remove categorical control effects.

    x_rank = rankdata(sample[feature])
    y_rank = rankdata(sample[target])

    control_matrix = pd.get_dummies(
        sample[controls].astype(str),
        drop_first=True,
        dtype=float
    )

    design = np.column_stack([
        np.ones(n),
        control_matrix.to_numpy()
    ])

    design_rank = np.linalg.matrix_rank(design)

    x_residual = x_rank - design @ np.linalg.lstsq(
        design, x_rank, rcond=None
    )[0]

    y_residual = y_rank - design @ np.linalg.lstsq(
        design, y_rank, rcond=None
    )[0]

    if (
        np.std(x_residual) < 1e-10
        or np.std(y_residual) < 1e-10
    ):
        return result

    rho = np.corrcoef(
        x_residual,
        y_residual
    )[0, 1]

    rho = float(np.clip(rho, -1, 1))

    degrees_freedom = n - design_rank - 1

    if degrees_freedom <= 0:
        return result

    t_stat = rho * np.sqrt(
        degrees_freedom /
        max(1 - rho**2, 1e-12)
    )

    p_value = 2 * t.sf(
        abs(t_stat),
        degrees_freedom
    )

    result.update({
        "rho": rho,
        "p_value": float(p_value),
        "control_df": design_rank - 1
    })

    return result

def apply_fdr(
    results,
    grouping_columns
):

    results = results.copy()

    results["q_value"] = np.nan
    results["fdr_significant"] = False

    for _, group in results.groupby(
        grouping_columns,
        dropna=False
    ):

        valid = group["p_value"].dropna()

        if valid.empty:
            continue

        # Benjamini–Hochberg, equivalent to the original multipletests fdr_bh.
        p = valid.to_numpy(dtype=float)
        order = np.argsort(p)
        ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
        sorted_q = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
        adjusted = np.empty_like(p)
        adjusted[order] = sorted_q
        rejected = adjusted <= ASSOCIATION_CONFIG["fdr_alpha"]

        results.loc[
            valid.index, "q_value"
        ] = adjusted

        results.loc[
            valid.index, "fdr_significant"
        ] = rejected

    return results


def build_association_tables(linked, eligible):
    specs=[("All","Unadjusted",linked,[]),("All","Draft year adjusted",linked,["draft_year"]),
           ("All",PRIMARY_MODEL,linked,ASSOCIATION_CONFIG["primary_controls"]),
           ("All","Year + NFL alignment adjusted",linked,ASSOCIATION_CONFIG["alignment_controls"])]
    for position in ["IOL","T"]:
        subset=linked.loc[linked["nfl_alignment_group"].eq(position)].copy()
        specs.extend([(position,"Unadjusted",subset,[]),(position,"Draft year adjusted",subset,["draft_year"])])
    rows=[]
    for population,model,sample,controls in specs:
        print(f"Evaluating: {population} | {model}",flush=True)
        for feature in eligible:
            for target in NFL_TARGETS:
                rows.append(dict(population=population,model=model,drill=FEATURE_TO_DRILL[feature],
                    feature=feature,target=target,target_family="Primary" if target in PRIMARY_TARGETS else "Supporting",
                    **calculate_association(sample,feature,target,controls)))
    associations=apply_fdr(pd.DataFrame(rows),["population","model","target_family"])
    associations["abs_rho"]=associations["rho"].abs()
    associations["exploratory_magnitude"]=associations["abs_rho"].ge(ASSOCIATION_CONFIG["exploratory_rho_threshold"])
    primary=associations.loc[associations["population"].eq("All") & associations["model"].eq(PRIMARY_MODEL)
                             & associations["target_family"].eq("Primary")].copy()
    adjustment=associations.loc[associations["population"].eq("All") & associations["target_family"].eq("Primary")].pivot(
        index=["drill","feature","target"],columns="model",values="rho").reset_index()
    adjustment["adjustment_change"]=adjustment[PRIMARY_MODEL]-adjustment["Unadjusted"]
    adjustment["absolute_adjustment_change"]=adjustment["adjustment_change"].abs()
    adjustment["direction_preserved"]=np.sign(adjustment[PRIMARY_MODEL])==np.sign(adjustment["Unadjusted"])
    joint=primary.pivot(index=["drill","feature"],columns="target",values="rho").reset_index().rename(
        columns={"movement_profile_balance_pp":"mpb_rho","pressure_over_expected_pp":"poe_rho"})
    joint["opposing_directions"]=joint["mpb_rho"]*joint["poe_rho"] < 0
    joint["minimum_absolute_rho"]=joint[["mpb_rho","poe_rho"]].abs().min(axis=1)
    joint["joint_exploratory_signal"]=joint["opposing_directions"] & joint["minimum_absolute_rho"].ge(ASSOCIATION_CONFIG["exploratory_rho_threshold"])
    joint["associated_direction"]=np.select([joint["mpb_rho"].gt(0)&joint["poe_rho"].lt(0),
        joint["mpb_rho"].lt(0)&joint["poe_rho"].gt(0)],["Higher feature values","Lower feature values"],default="Mixed")
    joint=joint.sort_values(["opposing_directions","minimum_absolute_rho"],ascending=False)
    pos=associations.loc[associations["population"].isin(["IOL","T"]) & associations["model"].eq("Draft year adjusted")].copy()
    comparison=pos.loc[pos["target_family"].eq("Primary")].pivot(index=["drill","feature","target"],columns="population",values="rho").reset_index()
    comparison["tackle_minus_iol_rho"]=comparison["T"]-comparison["IOL"]
    comparison["absolute_position_difference"]=comparison["tackle_minus_iol_rho"].abs()
    summary=associations.groupby(["population","model","target_family"]).agg(
        comparisons=("feature","size"),valid_comparisons=("rho","count"),median_absolute_rho=("abs_rho","median"),
        exploratory_magnitude_count=("exploratory_magnitude","sum"),fdr_significant_count=("fdr_significant","sum")).reset_index()
    return {"combine_effectiveness_associations.csv":associations,
            "combine_effectiveness_primary_adjusted.csv":primary,
            "combine_effectiveness_adjustment_comparison.csv":adjustment,
            "combine_effectiveness_joint_targets.csv":joint,
            "combine_effectiveness_position_associations.csv":pos,
            "combine_effectiveness_position_comparison.csv":comparison,
            "combine_effectiveness_association_summary.csv":summary}
