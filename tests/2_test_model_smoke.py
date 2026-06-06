# Import Libraries
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(os.getenv("APP_BASE", "/app" if os.path.exists("/app") else str(Path(__file__).parent.parent)))
PREPROCESSOR_PATH = BASE / "models" / "preprocessor.pkl"
MODEL_PATH        = BASE / "models" / "churn_pred_model.pkl"
PROCESSED_TEST    = BASE / "data" / "processed" / "test.csv"

# Constants
TARGET = "Churn"


def test_model_predicts_on_processed_rows():
    pre = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)

    df = pd.read_csv(PROCESSED_TEST)
    assert TARGET in df.columns, f"{TARGET} must exist in processed test CSV"

    X = df.drop(columns=[TARGET]).head(5)
    Xt_arr = pre.transform(X)
    feature_names = list(pre.get_feature_names_out())
    Xt = pd.DataFrame(Xt_arr, columns=feature_names)

    # Predictions
    y_pred = model.predict(Xt)
    assert y_pred.shape[0] == Xt.shape[0], "Predictions should match batch size"
    assert set(np.unique(y_pred)).issubset({0, 1}), "Predictions must be binary {0,1}"

    # Probabilities (if available)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(Xt)[:, 1]
        assert y_proba.shape[0] == Xt.shape[0], "Probabilities should match batch size"
        assert np.all((y_proba >= 0) & (y_proba <= 1)), "Probabilities must be in [0,1]"
