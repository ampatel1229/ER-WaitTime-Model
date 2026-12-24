"""Serializable prediction contract shared by evaluation and the dashboard."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer


@dataclass
class PredictionBundle:
    preprocessor: ColumnTransformer
    model: Any
    feature_columns: list[str]
    model_name: str
    training_ranges: dict
    metrics: dict[str, float] | None = None
    target_column: str = "wait_time_minutes"

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Apply identical simulation rules to a single scenario or a full test set."""
        features = frame[self.feature_columns]
        values = self.model.predict(self.preprocessor.transform(features))
        if not np.isfinite(values).all():
            raise ValueError("Model returned a non-finite wait time.")
        empty = (features.occupied_beds == 0) & (features.queue_length == 0)
        return np.where(empty, 0.0, np.maximum(values, 0.0))
