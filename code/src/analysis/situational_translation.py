"""Formation and actual-alignment sensitivity, Notebook 07 Cell 4.
The adjustment itself uses Combine metadata position (C/G/T) and draft class.
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from config import SITUATIONAL_CONFIG, SITUATIONAL_RELATIONSHIPS, PLAYER_PLAY_KEYS
from src.data_validation import require_unique_keys

def situational_rank_correlation(x, y, controls=None):

    x = rankdata(np.asarray(x, dtype=float))
    y = rankdata(np.asarray(y, dtype=float))

    if controls is not None:

        design = np.column_stack([
            np.ones(len(x)),
            controls,
        ])

        x = x - design @ np.linalg.lstsq(
            design, x, rcond=None
        )[0]

        y = y - design @ np.linalg.lstsq(
            design, y, rcond=None
        )[0]

    if (
        np.std(x) < 1e-10
        or np.std(y) < 1e-10
    ):
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


def situational_controls(data):

    return pd.get_dummies(
        data[["nfl_position", "draft_year"]].astype(str),
        drop_first=True,
        dtype=float,
    ).to_numpy()


def situational_interval(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    return tuple(np.quantile(values, [0.025, 0.975]))


def build_situational_profiles(combine, opportunities):
    require_unique_keys(combine,["nfl_id"],"Combine raw translation features")
    require_unique_keys(opportunities,PLAYER_PLAY_KEYS,"NFL translation opportunities")
    if set(combine["nfl_id"])!=set(opportunities["nfl_id"]):
        raise ValueError("Situational cohort differs from Combine player cohort.")
    formation = opportunities["offense_formation"].astype("string").str.strip().str.upper()
    alignment = opportunities["lined_up_position"].astype("string").str.strip().str.upper()
    shotgun = formation.eq("SHOTGUN").fillna(False)
    populations = {"All opportunities":opportunities,"Shotgun":opportunities.loc[shotgun],
                   "Shotgun IOL":opportunities.loc[shotgun&alignment.isin(["C","G","LG","RG"])],
                   "Shotgun T":opportunities.loc[shotgun&alignment.isin(["T","LT","RT"])]}
    coverage=pd.DataFrame([{"population":name,"opportunities":len(data),"players":data["nfl_id"].nunique(),
                            "games":data["game_id"].nunique(),"pct_of_all_opportunities":100*len(data)/len(opportunities)}
                           for name,data in populations.items()])
    parts=[]
    for name,population in populations.items():
        for relationship in SITUATIONAL_RELATIONSHIPS:
            f=relationship["nfl_feature"]
            eligible=population.loc[population[f"nfl_{relationship['window']}_pre_pressure_valid"].eq(True)&np.isfinite(population[f])]
            profiles=eligible.groupby("nfl_id").agg(
                valid_opportunities=(f,"size"),valid_games=("game_id","nunique"),
                nfl_median=(f,"median"),nfl_p90=(f,lambda x:x.quantile(SITUATIONAL_CONFIG["upper_quantile"]))).reset_index()
            c=relationship["combine_feature"]
            profiles["population"]=name
            profiles["relationship_id"]=relationship["relationship_id"]
            profiles["comparison_domain"]=relationship["domain"]
            profiles["priority"]=relationship["priority"]
            profiles["combine_feature"]=c
            profiles["nfl_feature"]=f
            profiles["sufficient_support"]=profiles["valid_opportunities"].ge(SITUATIONAL_CONFIG["minimum_opportunities"])
            profiles=profiles.merge(combine[["nfl_id","nfl_position","draft_year",c]],on="nfl_id",how="left",validate="one_to_one").rename(columns={c:"combine_value"})
            parts.append(profiles)
    profiles=pd.concat(parts,ignore_index=True)
    require_unique_keys(profiles,["nfl_id","population","relationship_id"],"situational player profiles")
    profiles["analysis_eligible"]=profiles["sufficient_support"]&np.isfinite(profiles["combine_value"])&np.isfinite(
        profiles["nfl_median"])&np.isfinite(profiles["nfl_p90"])&profiles["nfl_position"].notna()&profiles["draft_year"].notna()
    eligible=profiles.loc[profiles["analysis_eligible"]].copy()
    if not eligible["nfl_p90"].ge(eligible["nfl_median"]-1e-10).all():
        raise ValueError("Situational upper quantile below median.")
    support=eligible.groupby(["relationship_id","population"],observed=True).agg(
        eligible_players=("nfl_id","nunique"),total_opportunities=("valid_opportunities","sum"),
        median_opportunities=("valid_opportunities","median"),minimum_opportunities=("valid_opportunities","min"),
        median_games=("valid_games","median")).reset_index()
    return profiles,eligible,support,coverage,list(populations)


def situational_associations(eligible,population_order):
    rng=np.random.default_rng(SITUATIONAL_CONFIG["random_seed"])
    rows=[]
    for relationship in SITUATIONAL_RELATIONSHIPS:
        rid=relationship["relationship_id"]
        for population in population_order:
            data=eligible.loc[eligible["relationship_id"].eq(rid)&eligible["population"].eq(population)].copy()
            n=len(data)
            if n<SITUATIONAL_CONFIG["minimum_players"]:
                continue
            x=data["combine_value"].to_numpy()
            y=data["nfl_median"].to_numpy()
            z=data["nfl_p90"].to_numpy()
            controls=situational_controls(data)
            med=situational_rank_correlation(x,y)
            p90=situational_rank_correlation(x,z)
            adj_med=situational_rank_correlation(x,y,controls)
            adj_p90=situational_rank_correlation(x,z,controls)
            med_boot,p90_boot,diff_boot=[],[],[]
            for _ in range(SITUATIONAL_CONFIG["bootstrap_iterations"]):
                idx=rng.integers(0,n,size=n)
                m=situational_rank_correlation(x[idx],y[idx],controls[idx])
                p=situational_rank_correlation(x[idx],z[idx],controls[idx])
                med_boot.append(m)
                p90_boot.append(p)
                diff_boot.append(p-m)
            ml,mu=situational_interval(med_boot)
            pl,pu=situational_interval(p90_boot)
            dl,du=situational_interval(diff_boot)
            rows.append({"relationship_id":rid,"comparison_domain":relationship["domain"],"priority":relationship["priority"],
                         "population":population,"players":n,"median_opportunities":data["valid_opportunities"].median(),
                         "median_rho":med,"p90_rho":p90,"median_adjusted_rho":adj_med,"median_ci_lower":ml,"median_ci_upper":mu,
                         "p90_adjusted_rho":adj_p90,"p90_ci_lower":pl,"p90_ci_upper":pu,
                         "adjusted_rho_difference":adj_p90-adj_med,"difference_ci_lower":dl,"difference_ci_upper":du,
                         "absolute_association_change":abs(adj_p90)-abs(adj_med)})
    results=pd.DataFrame(rows)
    for name in ["median","p90","difference"]:
        results[f"{name}_ci_excludes_zero"]=results[f"{name}_ci_lower"].gt(0)|results[f"{name}_ci_upper"].lt(0)
    matched_rows=[]
    for relationship in SITUATIONAL_RELATIONSHIPS:
        rid=relationship["relationship_id"]
        data=eligible.loc[eligible["relationship_id"].eq(rid)]
        all_data=data.loc[data["population"].eq("All opportunities")]
        shotgun=data.loc[data["population"].eq("Shotgun")]
        matched=all_data.merge(shotgun[["nfl_id","nfl_median","nfl_p90"]],on="nfl_id",
                               suffixes=("_all","_shotgun"),validate="one_to_one")
        if len(matched)<SITUATIONAL_CONFIG["minimum_players"]:
            continue
        controls=situational_controls(matched)
        for stat in ["median","p90"]:
            all_rho=situational_rank_correlation(matched["combine_value"],matched[f"nfl_{stat}_all"],controls)
            shotgun_rho=situational_rank_correlation(matched["combine_value"],matched[f"nfl_{stat}_shotgun"],controls)
            matched_rows.append({"relationship_id":rid,"comparison_domain":relationship["domain"],"statistic":stat,
                                 "matched_players":len(matched),"all_adjusted_rho":all_rho,"shotgun_adjusted_rho":shotgun_rho,
                                 "rho_change":shotgun_rho-all_rho})
    summary=results.groupby("population",observed=True).agg(
        relationships=("relationship_id","size"),median_mean_absolute_rho=("median_adjusted_rho",lambda x:x.abs().mean()),
        p90_mean_absolute_rho=("p90_adjusted_rho",lambda x:x.abs().mean()),
        median_intervals_excluding_zero=("median_ci_excludes_zero","sum"),
        p90_intervals_excluding_zero=("p90_ci_excludes_zero","sum"),
        difference_intervals_excluding_zero=("difference_ci_excludes_zero","sum")).reindex(population_order).reset_index()
    return results,pd.DataFrame(matched_rows),summary


def build_situational_tables(combine,opportunities):
    profiles,eligible,support,coverage,order=build_situational_profiles(combine,opportunities)
    results,matched,summary=situational_associations(eligible,order)
    return {"situational_population_coverage.csv":coverage,"situational_player_profiles.csv":profiles,
            "situational_player_support.csv":support,"situational_movement_relationships.csv":results,
            "situational_matched_context.csv":matched,"situational_analytical_summary.csv":summary}
