"""SHAP explanations for predicted uplift.

Uplift models like the S/T/X-Learners are built from several sub-models, so there is
no single tree model whose SHAP values equal the uplift. We use a standard workaround:
a SURROGATE model, i.e. a single LightGBM regressor trained to copy the uplift scores. If it
copies them well (high R^2), its SHAP values explain the uplift model's behaviour.
"""

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


def fit_surrogate(X: pd.DataFrame, uplift: np.ndarray, seed: int = 42) -> tuple[LGBMRegressor, float]:
    """Train a regressor to mimic the uplift scores. Returns the model and its held-out R^2."""
    X_fit, X_chk, u_fit, u_chk = train_test_split(X, uplift, test_size=0.2, random_state=seed)
    model = LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                          min_child_samples=200, random_state=seed, verbose=-1)
    model.fit(X_fit, u_fit)
    return model, r2_score(u_chk, model.predict(X_chk))


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """Exact TreeSHAP values: how much each feature pushed each user's uplift up or down."""
    return shap.TreeExplainer(model).shap_values(X)


def importance(sv: np.ndarray, features: list[str]) -> pd.DataFrame:
    """Mean absolute SHAP value per feature (overall importance), largest first."""
    return (pd.DataFrame({"feature": features, "mean_abs_shap": np.abs(sv).mean(axis=0)})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))


def segment_importance(sv: np.ndarray, features: list[str], segments: pd.Series) -> pd.DataFrame:
    """Mean absolute SHAP per feature inside each segment (columns = segments)."""
    df = pd.DataFrame(np.abs(sv), columns=features)
    return df.groupby(np.asarray(segments)).mean().T
