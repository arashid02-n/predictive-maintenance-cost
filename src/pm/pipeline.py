"""The processing pipeline: features -> encoding and scaling -> (sampler) -> model.

Everything that learns from data sits inside one Pipeline, so in cross-validation
it is fitted on the training folds only.
"""

from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pm import config
from pm.features import EngineeredFeatures

RAW = "raw"
ENGINEERED = "raw + engineered"
FEATURE_SETS = [RAW, ENGINEERED]


def build_preprocessor(feature_set: str = ENGINEERED) -> Pipeline:
    """Feature engineering (optional), one-hot encoding of Type, standardised numeric features."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")

    numeric = list(config.NUMERIC_FEATURES)
    steps = []
    if feature_set == ENGINEERED:
        numeric += config.ENGINEERED_FEATURES
        steps.append(("engineer", EngineeredFeatures()))
    steps.append(
        (
            "encode_scale",
            # remainder="drop": a column that is not listed here can never reach a model.
            ColumnTransformer(
                [
                    ("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL_FEATURES),
                    ("num", StandardScaler(), numeric),
                ],
                remainder="drop",
                verbose_feature_names_out=False,
            ),
        )
    )
    return Pipeline(steps)


def build_pipeline(model, feature_set: str = ENGINEERED, sampler=None) -> Pipeline:
    """Full pipeline. ``sampler`` (e.g. SMOTE) is applied during fit only, never at prediction."""
    # Flat list of steps: an imblearn Pipeline cannot hold another Pipeline as a step.
    steps = list(build_preprocessor(feature_set).steps)
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return Pipeline(steps)


def make_models() -> dict:
    """Unfitted models of step 4, without any imbalance correction (that is step 5).

    Each model runs on one thread; the search parallelises over fits instead.
    """
    return {
        "Always healthy": DummyClassifier(strategy="constant", constant=0),
        "Logistic regression": LogisticRegression(max_iter=2000, random_state=config.SEED),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=config.SEED, n_jobs=1),
        "LightGBM": LGBMClassifier(
            random_state=config.SEED, n_jobs=1, deterministic=True, force_row_wise=True, verbosity=-1
        ),
    }


# Hyperparameter grids, identical for both feature sets.
PARAM_GRIDS = {
    "Always healthy": {},
    # L2 strength; alpha = 1/C (scikit-learn 1.10 replaces C with alpha).
    "Logistic regression": {"model__alpha": [0.01, 0.1, 1, 10, 100]},
    "Random forest": {
        "model__max_depth": [10, None],
        "model__max_features": ["sqrt", 0.7, 1.0],
    },
    "LightGBM": {
        "model__n_estimators": [50, 100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__num_leaves": [7, 15, 31],
        "model__min_child_samples": [10, 30],
    },
}
