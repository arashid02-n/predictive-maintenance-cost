"""Engineered features with a physical meaning (step 3)."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from pm import config

RPM_TO_RAD_PER_S = 2 * np.pi / 60


class EngineeredFeatures(TransformerMixin, BaseEstimator):
    """Append mechanical power and temperature difference to the raw features.

    * power [W] = torque [Nm] x angular velocity [rad/s]
    * temperature difference [K] = process temperature - air temperature

    Each row is computed from that row alone, so nothing is learned from the data.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[config.POWER] = X["Torque [Nm]"] * X["Rotational speed [rpm]"] * RPM_TO_RAD_PER_S
        X[config.TEMP_DIFF] = X["Process temperature [K]"] - X["Air temperature [K]"]
        return X

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.append(self.feature_names_in_, config.ENGINEERED_FEATURES)
