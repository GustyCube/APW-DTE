"""Priority scoring model using LightGBM."""

import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, classification_report
from .base_model import BaseMLModel


class PriorityScorer(BaseMLModel):
    """Predicts escalation risk for service requests."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        random_state: int = 42
    ):
        """
        Initialize priority scorer.

        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            num_leaves: Maximum number of leaves
            random_state: Random seed
        """
        super().__init__()
        self.model = LGBMClassifier(
            objective='binary',
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=5,
            class_weight='balanced',
            random_state=random_state,
            verbose=-1
        )

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None
    ) -> dict:
        """
        Train priority scoring model.

        Args:
            X: Training features
            y: Training target (escalation_event)
            X_val: Validation features
            y_val: Validation target

        Returns:
            Training metrics
        """
        # Prepare eval set if validation data provided
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]

        # Train model
        self.model.fit(
            X, y,
            eval_set=eval_set,
            callbacks=[lambda x: None]  # Suppress output
        )
        self.is_fitted = True

        # Compute metrics
        metrics = {}
        y_pred_proba = self.predict(X)
        metrics['train_auc'] = roc_auc_score(y, y_pred_proba)

        if X_val is not None and y_val is not None:
            y_val_pred_proba = self.predict(X_val)
            metrics['val_auc'] = roc_auc_score(y_val, y_val_pred_proba)

            # Precision at top 10%
            threshold = np.percentile(y_val_pred_proba, 90)
            y_val_pred = (y_val_pred_proba >= threshold).astype(int)
            precision = (y_val[y_val_pred == 1]).sum() / (y_val_pred.sum() + 1e-10)
            metrics['precision_at_10pct'] = precision

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict escalation probability (priority score).

        Args:
            X: Feature matrix

        Returns:
            Escalation probability [0, 1]
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before prediction")

        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance.

        Returns:
            DataFrame with feature names and importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained first")

        importance_df = pd.DataFrame({
            'feature': self.model.feature_name_,
            'importance': self.model.feature_importances_
        })
        importance_df = importance_df.sort_values('importance', ascending=False)

        return importance_df
