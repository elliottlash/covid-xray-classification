import pandas as pd
import numpy as np
import scikit_posthocs as sp
from scipy import stats
from itertools import combinations

METADATA_COLS = {"filename", "image_name", "class", "source", "path", "split", "sha256", "is_duplicate"}

def get_feature_cols(df, metrics=None, exclude=None):
    """Return explicit metrics list or auto-detect numeric feature columns."""
    if metrics is not None:
        return list(metrics)
    excluded = set(METADATA_COLS)
    if exclude is not None:
        excluded.update(exclude)
    return [
        c for c in df.select_dtypes(include="number").columns
        if c not in excluded
    ]


def compute_class_means(df, metrics=None, exclude=None):
    """Compute class-wise descriptive means and (Standard Deviations if needed)."""
    cols = get_feature_cols(df, metrics=metrics, exclude=exclude)
    agg_funcs = {m: "mean" for m in cols}
    return df.groupby("class").agg(agg_funcs)

def compute_class_medians_iqr(df, metrics=None, exclude=None):
    """Compute class-wise medians and interquartile ranges (Q3 - Q1)."""
    cols = get_feature_cols(df, metrics=metrics, exclude=exclude)
    grouped = df.groupby("class")[cols]
    medians = grouped.median()
    q75 = grouped.quantile(0.75)
    q25 = grouped.quantile(0.25)
    iqr = q75 - q25

    out = pd.DataFrame(index=medians.index)
    for col in cols:
        out[f"{col}_median"] = medians[col]
        out[f"{col}_iqr"] = iqr[col]
    return out
    
def run_kruskal_wallis(df, metrics=None, exclude=None):
    """Run cross-class non-parametric Kruskal-Wallis omnibus tests with epsilon-squared effect size."""
    cols = get_feature_cols(df, metrics=metrics, exclude=exclude)
    rows = []
    for col in cols:
        valid = df[["class", col]].dropna()
        groups = [group[col].values for _, group in valid.groupby("class")]
        h_stat, p_val = stats.kruskal(*groups)
        n_total = len(valid)
        eps_sq = float(h_stat / (n-total - 1)) if n_total > 1 else np.nan
        rows.append(
            {
                "metric": col,
                "n": int(n_total),
                "H_statistic": float(h_stat),
                "epsilon_squared": eps_sq,
                "p_value": float(p_val),
                "significant_alpha_0.05": bool(p_val < 0.05),
            }
        )
    return pd.DataFrame(rows)


def run_posthoc_dunn(df, metrics=None, exclude=None, p_adjust="bonferroni"):
    """Run pairwise Dunn's post-hoc tests with p-value adjustment."""
    cols = get_feature_cols(df, metrics=metrics, )
    return {
        col: sp.posthoc_dunn(df, val_col=col, group_col="class", p_adjust=p_adjust)
        for col in cols
    }

def run_pairwise_mann_whitney(df, metrics=None, exclude=None, group_col="class"):
    """Run two-sided pairwise Mann-Whitney U tests across all class pairs with Bonferroni correction and rank-biserial r."""
    cols = get_feature_cols(df, metrics=metrics, exclude=exclude)
    classes = sorted(df[group_col].dropna().unique())
    pairs = list(combinations(classes, 2))
    n_tests = len(pairs)

    rows = []
    for col in cols:
        for group_a, group_b in pairs:
            a_vals = df.loc[df[group_col] == group_a, col].dropna().values
            b_vals = df.loc[df[group_col] == group_b, col].dropna().values
            n_a = len(a_vals)
            n_b = len(b_vals)

            u_stat, p_val = stats.mannwhitneyu(a_vals, b_vals, alternative="two-sided")
            p_adj = min(float(p_val) * n_tests, 1.0)
            rank_biserial_r = float(1.0 - (2.0 * u_stat) / (n_a * n_b)) if (n_a * n_b) > 0 else np.nan

            rows.append(
                {
                    "metric": col,
                    "group_a": group_a,
                    "group_b": group_b,
                    "n_a": int(n_a),
                    "n_b": int(n_b),
                    "median_a": float(np.median(a_vals)),
                    "median_b": float(np.median(b_vals)),
                    "U_statistic": float(u_stat),
                    "p_value_raw": float(p_val),
                    "p_value_bonferroni": p_adj,
                    "rank_biserial_r": rank_biserial_r,
                    "significant_alpha_0.05": bool(p_adj < 0.05),
                }
            )
    return pd.DataFrame(rows)
    
def run_mann_whitney_two_group(df, group_col, group_a, group_b, metrics=None):
    """Run two-sided Mann-Whitney U tests comparing two subgroups across metrics."""
    cols = get_feature_cols(df, metrics)
    rows = []
    for col in cols:
        a_vals = df.loc[df[group_col] == group_a, col].dropna().values
        b_vals = df.loc[df[group_col] == group_b, col].dropna().values
        u_stat, p_val = stats.mannwhitneyu(a_vals, b_vals, alternative="two-sided")
        rows.append(
            {
                "metric": col,
                "group_a": group_a,
                "n_a": len(a_vals),
                "median_a": float(np.median(a_vals)),
                "group_b": group_b,
                "n_b": len(b_vals),
                "median_b": float(np.median(b_vals)),
                "U_statistic": float(u_stat),
                "p_value": float(p_val),
                "significant_alpha_0.05": p_val < 0.05,
            }
        )
    return pd.DataFrame(rows)

