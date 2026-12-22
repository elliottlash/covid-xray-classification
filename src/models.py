import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.stats import get_feature_cols
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, 
    classification_report, confusion_matrix,
    f1_score, recall_score,
)

def train_evaluate_random_forest(
    df,
    features=None,
    test_size=0.2,
    n_estimators=1000,
    random_state=42,
):
    """Train and evaluate a balanced Random Forest classifier."""
    cols = get_feature_cols(df, features)
    X = df[cols]
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    return {
        "features_used": cols,
        "accuracy": accuracy_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred),
    }

def load_split_dataset(metrics_df, splits_df):
    key = "filename" if "filename" in metrics_df.columns else metrics_df.columns[0]
    merged = metrics_df.merge(splits_df[[key, "split"]], on=key, how="inner")
    train_df = merged[merged["split"] == "train"].reset_index(drop=True)
    val_df = merged[merged["split"] == "val"].reset_index(drop=True)
    test_df = merged[merged["split"] == "test"].reset_index(drop=True)
    return merged, train_df, val_df, test_df

def build_classical_models(seed=42):
    return {
        "RandomForest": RandomForestClassifier(n_estimators=1000, class_weight="balanced", random_state=seed, n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=seed),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance")),
    }

def evaluate_split(est, train_df, eval_df, cols, label_col="class"):
    est.fit(train_df[cols], train_df[label_col])
    preds = est.predict(eval_df[cols])
    present = sorted(eval_df[label_col].unique())
    rec = recall_score(eval_df[label_col], preds, labels=present, average=None, zero_division=0)
    return {"macro_f1": f1_score(eval_df[label_col], preds, labels=present, average="macro", zero_division=0),
            "bal_acc": balanced_accuracy_score(eval_df[label_col], preds), "recall_map": dict(zip(present, rec))}

def run_benchmark_suite(train_df, val_df, test_df, cols, label_col="class", seed=42):
    rows, cms = [], {}
    class_names = sorted(train_df[label_col].unique())
    for name, est in build_classical_models(seed=seed).items():
        est.fit(train_df[cols], train_df[label_col])
        for split_name, eval_df in [("val", val_df), ("test", test_df)]:
            preds = est.predict(eval_df[cols])
            rec = recall_score(eval_df[label_col], preds, labels=class_names, average=None, zero_division=0)
            row = {"model": name, "split": split_name, "n_eval": len(eval_df), "accuracy": accuracy_score(eval_df[label_col], preds),
                   "balanced_accuracy": balanced_accuracy_score(eval_df[label_col], preds),
                   "macro_f1": f1_score(eval_df[label_col], preds, labels=class_names, average="macro", zero_division=0)}
            row.update({f"recall_{c}": r for c, r in zip(class_names, rec)})
            rows.append(row)
            cms[f"{name}_{split_name}"] = pd.DataFrame(confusion_matrix(eval_df[label_col], preds, labels=class_names), index=class_names, columns=class_names)
    return pd.DataFrame(rows), cms

def run_source_group_cv(df, cols, label_col="class", group_col="source", seed=42):
    gkf, fold_rows = GroupKFold(n_splits=df[group_col].nunique()), []
    for name in build_classical_models(seed=seed):
        for train_idx, eval_idx in gkf.split(df[cols], df[label_col], groups=df[group_col]):
            train_df, eval_df = df.iloc[train_idx], df.iloc[eval_idx]
            est = build_classical_models(seed=seed)[name]
            est.fit(train_df[cols], train_df[label_col])
            preds = est.predict(eval_df[cols])
            present = sorted(eval_df[label_col].unique())
            fold_rows.append({"model": name, "held_out_source": eval_df[group_col].iloc[0], "n_eval": len(eval_df), "n_classes_present": len(present),
                              "accuracy": accuracy_score(eval_df[label_col], preds), "balanced_accuracy": balanced_accuracy_score(eval_df[label_col], preds),
                              "macro_f1": f1_score(eval_df[label_col], preds, labels=present, average="macro", zero_division=0)})
    fold_df = pd.DataFrame(fold_rows)
    summary_df = fold_df.groupby("model", as_index=False)[["accuracy", "balanced_accuracy", "macro_f1"]].agg(["mean", "std"])
    return fold_df, summary_df

