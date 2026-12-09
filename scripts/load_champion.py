"""Load the model aliased "champion" from the MLflow registry and predict a few rows.

The tracking URI comes from MLFLOW_TRACKING_URI (default http://localhost:5000).
"""

import os

import mlflow
import pandas as pd

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
model = mlflow.pyfunc.load_model("models:/credit-default@champion")

rows = pd.read_csv("data/sample/credit_sample.csv").drop(columns=["default"]).head(5)
print("Predictions:", model.predict(rows))
