"""Chronological batch Random Forest reference (fit once, then score later rows)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .preprocessing import is_attack


def batch_random_forest(data: pd.DataFrame, train_fraction=.7):
    """Fit a conventional model once on the earlier period; evaluate the later period."""
    if len(data) < 20:
        return None
    labels = data["Label"].map(is_attack).astype(int)
    cut = max(1, min(len(data) - 1, int(len(data) * train_fraction)))
    x = data.drop(columns=["Label"]).copy()
    # Timestamps identify ordering, not an attack signature; omit from features.
    x = x.drop(columns=[c for c in x.columns if c.lower() == "timestamp"], errors="ignore")
    cats = list(x.select_dtypes(include=["object", "category"]).columns)
    nums = [c for c in x.columns if c not in cats]
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), nums),
        ("categorical", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))]), cats),
    ])
    model = Pipeline([("prep", prep), ("rf", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1))])
    X = X.replace([np.inf, -np.inf], np.nan)
    model.fit(x.iloc[:cut], labels.iloc[:cut])
    truth = labels.iloc[cut:]
    pred = model.predict(x.iloc[cut:])
    score = model.predict_proba(x.iloc[cut:])[:, 1]
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    return {"model": "Batch Random Forest (fixed)", "train_records": cut, "test_records": len(data)-cut,
            "accuracy": accuracy_score(truth, pred), "precision": precision_score(truth, pred, zero_division=0),
            "recall": recall_score(truth, pred, zero_division=0), "f1": f1_score(truth, pred, zero_division=0),
            "roc_auc": roc_auc_score(truth, score) if truth.nunique() > 1 else float("nan"),
            "fpr": fp / (fp + tn) if fp + tn else 0.0}
