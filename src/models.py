from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.stats import get_feature_cols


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
