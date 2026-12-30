"""Predefined Combine-to-NFL movement translation (Notebook 07, Cells 1–3).
Player-level associations only; adjustment uses Combine metadata position groups.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata

from config import CORRELATION_CONFIG, ADJUSTMENT_CONFIG, NFL_TRANSLATION_MAPPING
from src.data_validation import require_unique_keys

def bootstrap_spearman_ci(
    x,
    y,
    n_bootstrap=5000,
    confidence_level=0.95,
    *, rng,
):
    """
    Paired player-level bootstrap confidence interval
    for Spearman rank correlation.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(x)

    indices = rng.integers(
        0, n, size=(n_bootstrap, n)
    )

    # Recalculate ranks within each bootstrap sample.
    x_rank = rankdata(x[indices], axis=1)
    y_rank = rankdata(y[indices], axis=1)

    x_centered = x_rank - x_rank.mean(
        axis=1, keepdims=True
    )

    y_centered = y_rank - y_rank.mean(
        axis=1, keepdims=True
    )

    numerator = np.sum(
        x_centered * y_centered, axis=1
    )

    denominator = np.sqrt(
        np.sum(x_centered ** 2, axis=1)
        * np.sum(y_centered ** 2, axis=1)
    )

    correlations = np.divide(
        numerator,
        denominator,
        out=np.full(n_bootstrap, np.nan),
        where=denominator > 0,
    )

    correlations = correlations[
        np.isfinite(correlations)
    ]

    if len(correlations) == 0:
        return np.nan, np.nan

    alpha = 1 - confidence_level

    return tuple(
        np.quantile(
            correlations,
            [alpha / 2, 1 - alpha / 2],
        )
    )


def holm_adjust(p_values):
    """
    Holm family-wise multiple-testing adjustment.
    """

    p_values = np.asarray(p_values, dtype=float)

    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.flatnonzero(
        np.isfinite(p_values)
    )

    if len(valid_indices) == 0:
        return adjusted

    ordered_indices = valid_indices[
        np.argsort(p_values[valid_indices])
    ]

    m = len(ordered_indices)

    ordered_adjusted = np.maximum.accumulate(
        p_values[ordered_indices]
        * (m - np.arange(m))
    )

    adjusted[ordered_indices] = np.minimum(
        ordered_adjusted, 1.0
    )

    return adjusted


def build_control_matrix(sample, controls):
    """
    Construct categorical control variables with an intercept.
    """

    matrices = [np.ones((len(sample), 1))]

    for column in controls:

        indicators = pd.get_dummies(
            sample[column].astype(str),
            drop_first=True,
            dtype=float,
        )

        matrices.append(indicators.to_numpy())

    return np.column_stack(matrices)


def residualize(values, design):
    """
    Remove the linear contribution of control variables.
    """

    coefficients = np.linalg.lstsq(
        design, values, rcond=None
    )[0]

    return values - design @ coefficients


def adjusted_rank_correlation(x, y, design):
    """
    Partial rank correlation using residualized ranks.
    """

    x_rank = rankdata(x)
    y_rank = rankdata(y)

    x_residual = residualize(x_rank, design)
    y_residual = residualize(y_rank, design)

    if (
        np.std(x_residual) < 1e-10
        or np.std(y_residual) < 1e-10
    ):
        return np.nan

    return np.corrcoef(
        x_residual, y_residual
    )[0, 1]


def stratified_adjusted_bootstrap(
    sample,
    x_col,
    y_col,
    controls,
    n_bootstrap=2000,
    *, rng,
):
    """
    Bootstrap players within position-group/draft-class strata.
    """

    sample = sample.reset_index(drop=True)

    x = sample[x_col].to_numpy(dtype=float)
    y = sample[y_col].to_numpy(dtype=float)

    design = build_control_matrix(sample, controls)

    strata = list(
        sample.groupby(
            ["combine_position_group", "draft_year"],
            observed=True,
        ).indices.values()
    )

    estimates = []

    for _ in range(n_bootstrap):

        indices = np.concatenate([
            rng.choice(
                group_indices,
                size=len(group_indices),
                replace=True,
            )
            for group_indices in strata
        ])

        rho = adjusted_rank_correlation(
            x[indices],
            y[indices],
            design[indices],
        )

        if np.isfinite(rho):
            estimates.append(rho)

    if len(estimates) == 0:
        return np.nan, np.nan

    return tuple(
        np.quantile(estimates, [0.025, 0.975])
    )


def relationship_sample(row, source):
    x = pd.to_numeric(source[row.combine_feature], errors="coerce")
    y = pd.to_numeric(source[row.nfl_feature], errors="coerce")
    valid = np.isfinite(x)&np.isfinite(y)
    if row.analysis_priority=="exploratory":
        valid &= source["nfl_pre_pressure_reversal_events"].ge(CORRELATION_CONFIG["minimum_reversal_events"])
    return source.loc[valid].copy()


def link_translation_players(combine, nfl, mapping):
    """One-to-one linkage onto identical audited player membership."""
    require_unique_keys(combine,["nfl_id"],"Combine profiles")
    require_unique_keys(nfl,["nfl_id"],"NFL movement profiles")
    if set(combine["nfl_id"])!=set(nfl["nfl_id"]):
        raise ValueError("Combine and NFL movement cohorts differ.")
    expected = pd.DataFrame(NFL_TRANSLATION_MAPPING,columns=["combine_feature","nfl_feature","analysis_priority","comparison_domain"])
    if not mapping.reset_index(drop=True).equals(expected):
        raise ValueError("Original predefined translation mapping changed.")
    order = mapping["analysis_priority"].map({"primary":0,"secondary":1,"exploratory":2})
    mapping = mapping.assign(_priority=order).sort_values("_priority",kind="stable").drop(columns="_priority").reset_index(drop=True)
    overlap = (set(combine)&set(nfl))-{"nfl_id"}
    if overlap:
        raise ValueError(f"Unexpected overlapping player columns: {overlap}")
    analysis = combine.merge(nfl,on="nfl_id",how="inner",validate="one_to_one").copy()
    analysis["combine_position_group"] = analysis["nfl_position"].map({"C":"IOL","G":"IOL","T":"T"})
    if analysis["combine_position_group"].isna().any():
        raise ValueError("Missing Combine metadata position group.")
    rows = []
    for row in mapping.itertuples(index=False):
        sample = relationship_sample(row,analysis)
        rows.append({"comparison_domain":row.comparison_domain,"combine_feature":row.combine_feature,
                     "nfl_feature":row.nfl_feature,"priority":row.analysis_priority,
                     "combine_valid":int(np.isfinite(pd.to_numeric(analysis[row.combine_feature],errors="coerce")).sum()),
                     "nfl_valid":int(np.isfinite(pd.to_numeric(analysis[row.nfl_feature],errors="coerce")).sum()),
                     "eligible_players":len(sample),"coverage_pct":100*len(sample)/len(analysis),
                     "IOL":int(sample["combine_position_group"].eq("IOL").sum()),"T":int(sample["combine_position_group"].eq("T").sum()),
                     **{f"players_{year}":int(sample["draft_year"].eq(year).sum()) for year in sorted(analysis["draft_year"].unique())}})
    return analysis,mapping,pd.DataFrame(rows)


def initial_relationships(analysis,mapping):
    rng = np.random.default_rng(CORRELATION_CONFIG["random_state"])
    rows, samples = [], {}
    for rid,row in enumerate(mapping.itertuples(index=False),1):
        sample = relationship_sample(row,analysis)
        x,y = sample[row.combine_feature].to_numpy(),sample[row.nfl_feature].to_numpy()
        n=len(sample)
        samples[rid]=sample
        if n<5 or np.unique(x).size<2 or np.unique(y).size<2:
            rho=p=pearson=lower=upper=np.nan
        else:
            rho,p = spearmanr(x,y)
            pearson,_ = pearsonr(x,y)
            lower,upper = bootstrap_spearman_ci(x,y,CORRELATION_CONFIG["bootstrap_iterations"],
                                                CORRELATION_CONFIG["confidence_level"],rng=rng)
        rows.append({"relationship_id":rid,"comparison_domain":row.comparison_domain,
                     "combine_feature":row.combine_feature,"nfl_feature":row.nfl_feature,"priority":row.analysis_priority,
                     "players":n,"IOL_players":int(sample["combine_position_group"].eq("IOL").sum()),
                     "T_players":int(sample["combine_position_group"].eq("T").sum()),"spearman_rho":rho,
                     "ci_lower":lower,"ci_upper":upper,"pearson_r":pearson,"p_value":p})
    table=pd.DataFrame(rows)
    table["p_holm"]=np.nan
    for _,g in table.groupby("priority"):
        table.loc[g.index,"p_holm"]=holm_adjust(g["p_value"].to_numpy())
    table["ci_excludes_zero"]=table["ci_lower"].gt(0)|table["ci_upper"].lt(0)
    table["absolute_rho"]=table["spearman_rho"].abs()
    table["holm_p_below_0p05"]=table["p_holm"].lt(.05)
    return table,samples


def adjusted_relationships(mapping,samples):
    rng=np.random.default_rng(ADJUSTMENT_CONFIG["random_state"])
    rows,subgroups=[],[]
    for rid,row in enumerate(mapping.itertuples(index=False),1):
        sample=samples[rid].copy()
        if sample[[row.combine_feature,row.nfl_feature,"combine_position_group","draft_year"]].isna().any().any():
            raise ValueError("Null fields in eligible translation sample.")
        x,y=sample[row.combine_feature].to_numpy(),sample[row.nfl_feature].to_numpy()
        unadjusted=spearmanr(x,y).statistic
        position=adjusted_rank_correlation(x,y,build_control_matrix(sample,["combine_position_group"]))
        year=adjusted_rank_correlation(x,y,build_control_matrix(sample,["draft_year"]))
        full_controls=["combine_position_group","draft_year"]
        full=adjusted_rank_correlation(x,y,build_control_matrix(sample,full_controls))
        lower,upper=stratified_adjusted_bootstrap(sample,row.combine_feature,row.nfl_feature,full_controls,
                                                 ADJUSTMENT_CONFIG["bootstrap_iterations"],rng=rng)
        rows.append({"relationship_id":rid,"comparison_domain":row.comparison_domain,
                     "combine_feature":row.combine_feature,"nfl_feature":row.nfl_feature,"priority":row.analysis_priority,
                     "players":len(sample),"unadjusted_rho":unadjusted,"position_adjusted_rho":position,
                     "class_adjusted_rho":year,"fully_adjusted_rho":full,"ci_lower":lower,"ci_upper":upper,
                     "adjustment_change":full-unadjusted})
        for group in ["IOL","T"]:
            sub=sample.loc[sample["combine_position_group"].eq(group)]
            rho=class_rho=np.nan
            if len(sub)>=ADJUSTMENT_CONFIG["minimum_subgroup_players"] and sub[row.combine_feature].nunique()>1 and sub[row.nfl_feature].nunique()>1:
                sx,sy=sub[row.combine_feature].to_numpy(),sub[row.nfl_feature].to_numpy()
                rho=spearmanr(sx,sy).statistic
                class_rho=adjusted_rank_correlation(sx,sy,build_control_matrix(sub,["draft_year"]))
            subgroups.append({"relationship_id":rid,"comparison_domain":row.comparison_domain,
                              "priority":row.analysis_priority,"position_group":group,"players":len(sub),
                              "spearman_rho":rho,"class_adjusted_rho":class_rho})
    table=pd.DataFrame(rows)
    table["ci_excludes_zero"]=table["ci_lower"].gt(0)|table["ci_upper"].lt(0)
    return table,pd.DataFrame(subgroups)


def build_translation_tables(combine,nfl,mapping):
    analysis,mapping,coverage=link_translation_players(combine,nfl,mapping)
    initial,samples=initial_relationships(analysis,mapping)
    adjusted,subgroups=adjusted_relationships(mapping,samples)
    return {"combine_nfl_analysis_player_profiles.csv":analysis,"combine_nfl_analysis_mapping.csv":mapping,
            "combine_nfl_relationship_coverage.csv":coverage,"combine_nfl_initial_relationships.csv":initial,
            "combine_nfl_adjusted_relationships.csv":adjusted,"combine_nfl_position_relationships.csv":subgroups}
