import pandas as pd
import scikit_posthocs as sp
from scipy import stats

METADATA_COLS = {"filename", "image_name", "class", "source", "path"}


def get_feature_cols(df, metrics=None):
    """Return explicit metrics list or auto-detect numeric feature columns."""
    if metrics is not None:
        return metrics
    return [
        c for c in df.select_dtypes(include="number").columns
        if c not in METADATA_COLS
    ]


def compute_class_means(df, metrics=None):
    """Compute Table 1 class-wise descriptive means."""
    cols = get_feature_cols(df, metrics)
    agg_funcs = {m: "mean" for m in cols}
    return df.groupby("class").agg(agg_funcs)


def run_kruskal_wallis(df, metrics=None):
    """Run non-parametric Kruskal-Wallis omnibus tests across classes."""
    cols = get_feature_cols(df, metrics)
    rows = []
    for col in cols:
        groups = [group[col].dropna().values for _, group in df.groupby("class")]
        h_stat, p_val = stats.kruskal(*groups)
        rows.append(
            {
                "metric": col,
                "H_statistic": h_stat,
                "p_value": p_val,
                "significant_alpha_0.05": p_val < 0.05,
            }
        )
    return pd.DataFrame(rows)


def run_posthoc_dunn(df, metrics=None, p_adjust="bonferroni"):
    """Run pairwise Dunn's post-hoc tests with p-value adjustment."""
    cols = get_feature_cols(df, metrics)
    return {
        col: sp.posthoc_dunn(df, val_col=col, group_col="class", p_adjust=p_adjust)
        for col in cols
    }
