"""
load_soybean.py

Fetches the UCI Soybean (Large) dataset, cleans it, and returns
train/test splits ready for both ML models and fuzzy evaluation.

Dataset: 307 instances, 35 categorical features, 19 disease classes.
Source : https://archive.ics.uci.edu/dataset/90/soybean+large
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


# ------------------------------------------------------------------ #
#  Column names (from UCI documentation)
# ------------------------------------------------------------------ #
FEATURE_NAMES = [
    "date", "plant-stand", "precip", "temp", "hail", "crop-hist",
    "area-damaged", "severity", "seed-tmt", "germination",
    "plant-growth", "leaves", "leafspots-halo", "leafspots-marg",
    "leafspot-size", "leaf-shread", "leaf-malf", "leaf-mild",
    "stem", "lodging", "stem-cankers", "canker-lesion",
    "fruiting-bodies", "external-decay", "mycelium", "int-discolor",
    "sclerotia", "fruit-pods", "fruit-spots", "seed",
    "mold-growth", "seed-discolor", "seed-size", "shriveling", "roots",
]


# ------------------------------------------------------------------ #
#  Feature value labels (for interpretability)
# ------------------------------------------------------------------ #
FEATURE_VALUE_LABELS = {
    "precip":          {0: "lt-norm", 1: "norm", 2: "gt-norm"},
    "temp":            {0: "lt-norm", 1: "norm", 2: "gt-norm"},
    "leaves":          {0: "normal", 1: "abnormal"},
    "leafspots-halo":  {0: "absent", 1: "yellow-halos", 2: "no-yellow-halos"},
    "leafspots-marg":  {0: "w-s-marg", 1: "no-w-s-marg"},
    "leafspot-size":   {0: "lt-1/8", 1: "gt-1/8"},
    "leaf-mild":       {0: "absent", 1: "upper-surf", 2: "lower-surf"},
    "stem":            {0: "normal", 1: "abnormal"},
    "stem-cankers":    {0: "absent", 1: "below-soil", 2: "above-soil", 3: "above-sec-nde"},
    "canker-lesion":   {0: "dna", 1: "brown", 2: "dk-brown-blk", 3: "tan"},
    "fruiting-bodies": {0: "absent", 1: "present"},
    "external-decay":  {0: "absent", 1: "firm-and-dry", 2: "watery"},
    "mycelium":        {0: "absent", 1: "present"},
    "int-discolor":    {0: "none", 1: "brown", 2: "black"},
    "sclerotia":       {0: "absent", 1: "present"},
    "roots":           {0: "normal", 1: "rotted", 2: "galls-cysts"},
    "mold-growth":     {0: "absent", 1: "present"},
    "seed":            {0: "normal", 1: "abnormal"},
    "plant-growth":    {0: "normal", 1: "abnormal"},
}


def _fetch_with_ucimlrepo():
    """Try the official UCI ML Repository package."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=90)
    X = dataset.data.features.copy()
    y = dataset.data.targets.iloc[:, 0].copy()
    return X, y


def _fetch_from_url():
    """Fallback: download raw data from UCI archive."""
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "soybean/soybean-large.data"
    )
    columns = ["class"] + FEATURE_NAMES
    df = pd.read_csv(url, header=None, names=columns, na_values="?")
    y = df["class"]
    X = df.drop(columns=["class"])
    return X, y


def load_soybean(test_size=0.2, random_state=42):
    """
    Load and preprocess the UCI Soybean (Large) dataset.

    Returns
    -------
    dict with keys:
        X_train, X_test       : np.ndarray of integer-encoded features
        y_train, y_test        : np.ndarray of string class labels
        feature_names          : list[str]
        class_names            : list[str]  (sorted unique classes)
        df_train, df_test      : pd.DataFrames (for fuzzy system access)
    """
    # ----- Fetch data -----
    try:
        X, y = _fetch_with_ucimlrepo()
        print("[data] Loaded via ucimlrepo package.")
    except Exception:
        try:
            X, y = _fetch_from_url()
            print("[data] Loaded from UCI archive URL.")
        except Exception as e:
            raise RuntimeError(
                "Could not load soybean dataset. Install ucimlrepo:\n"
                "  pip install ucimlrepo\n"
                f"Original error: {e}"
            )

    # ----- Ensure column names -----
    if list(X.columns[:3]) != FEATURE_NAMES[:3]:
        X.columns = FEATURE_NAMES

    # ----- Convert everything to numeric, coerce errors to NaN -----
    X = X.apply(pd.to_numeric, errors="coerce")

    # ----- Drop classes with fewer than 5 samples -----
    class_counts = y.value_counts()
    valid_classes = class_counts[class_counts >= 5].index
    mask = y.isin(valid_classes)
    X = X[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)

    print(f"[data] {len(X)} samples, {X.shape[1]} features, "
          f"{y.nunique()} disease classes.")

    # ----- Impute missing values with per-column mode -----
    imputer = SimpleImputer(strategy="most_frequent")
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns,
    ).astype(int)

    # ----- Train / test split (stratified) -----
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    class_names = sorted(y.unique())

    return {
        "X_train": X_train.values,
        "X_test": X_test.values,
        "y_train": y_train.values,
        "y_test": y_test.values,
        "feature_names": list(X.columns),
        "class_names": class_names,
        "df_train": X_train.reset_index(drop=True),
        "df_test": X_test.reset_index(drop=True),
    }


if __name__ == "__main__":
    data = load_soybean()
    print(f"\nTrain: {len(data['X_train'])} samples")
    print(f"Test : {len(data['X_test'])} samples")
    print(f"Classes: {data['class_names']}")
