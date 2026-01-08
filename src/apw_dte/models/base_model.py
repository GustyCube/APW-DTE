"""Base class for ML models."""

from abc import ABC, abstractmethod
from pathlib import Path
import pandas as pd
import numpy as np


class BaseMLModel(ABC):
    """Abstract base class for all ML models."""

    def __init__(self):
        """Initialize base model."""
        self.model = None
        self.is_fitted = False

    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the model.

        Args:
            X: Feature matrix
            y: Target variable
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Feature matrix

        Returns:
            Predictions
        """
        pass

    def save(self, path: Path) -> None:
        """
        Save model to disk using joblib.

        Args:
            path: Path to save model
        """
        import joblib

        if not self.is_fitted:
            raise ValueError("Cannot save unfitted model")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> 'BaseMLModel':
        """
        Load model from disk.

        Args:
            path: Path to load model from

        Returns:
            Loaded model
        """
        import joblib

        model = joblib.load(path)

        if not isinstance(model, cls):
            raise ValueError(f"Loaded model is not instance of {cls.__name__}")

        return model
