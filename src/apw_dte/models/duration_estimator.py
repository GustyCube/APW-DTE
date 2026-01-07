"""Duration estimation model using LightGBM."""

import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from .base_model import BaseMLModel


class DurationEstimator(BaseMLModel):
    """Estimates job completion duration for service requests."""

    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        random_state: int = 42
    ):
        """
        Initialize duration estimator.

        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            num_leaves: Maximum number of leaves
            random_state: Random seed
        """
        super().__init__()
        self.model = LGBMRegressor(
            objective='regression',
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=5,
            random_state=random_state,
            verbose=-1
        )

        # For uncertainty bounds
        self.model_lower = None
        self.model_upper = None

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        train_quantiles: bool = False
    ) -> dict:
        """
        Train duration estimation model.

        Args:
            X: Training features
            y: Training target (duration in minutes)
            X_val: Validation features
            y_val: Validation target
            train_quantiles: Whether to train quantile models for uncertainty

        Returns:
            Training metrics
        """
        # Prepare eval set
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]

        # Train main model
        self.model.fit(
            X, y,
            eval_set=eval_set,
            callbacks=[lambda x: None]
        )
        self.is_fitted = True

        # Train quantile models for uncertainty bounds
        if train_quantiles:
            self.model_lower = LGBMRegressor(
                objective='quantile',
                alpha=0.1,
                n_estimators=80,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
                verbose=-1
            )
            self.model_lower.fit(X, y, callbacks=[lambda x: None])

            self.model_upper = LGBMRegressor(
                objective='quantile',
                alpha=0.9,
                n_estimators=80,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
                verbose=-1
            )
            self.model_upper.fit(X, y, callbacks=[lambda x: None])

        # Compute metrics
        metrics = {}
        y_pred = self.predict(X)
        metrics['train_rmse'] = np.sqrt(mean_squared_error(y, y_pred))
        metrics['train_mae'] = mean_absolute_error(y, y_pred)
        metrics['train_r2'] = r2_score(y, y_pred)

        if X_val is not None and y_val is not None:
            y_val_pred = self.predict(X_val)
            metrics['val_rmse'] = np.sqrt(mean_squared_error(y_val, y_val_pred))
            metrics['val_mae'] = mean_absolute_error(y_val, y_val_pred)
            metrics['val_r2'] = r2_score(y_val, y_val_pred)

        return metrics

    def predict(self, X: pd.DataFrame, return_bounds: bool = False) -> np.ndarray:
        """
        Predict job duration.

        Args:
            X: Feature matrix
            return_bounds: Whether to return uncertainty bounds

        Returns:
            Duration predictions in minutes (or tuple with bounds if requested)
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before prediction")

        predictions = self.model.predict(X)

        if return_bounds and self.model_lower is not None:
            lower_bounds = self.model_lower.predict(X)
            upper_bounds = self.model_upper.predict(X)
            return predictions, lower_bounds, upper_bounds

        return predictions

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
