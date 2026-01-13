"""Feature engineering for ML models."""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List


class FeatureEngineer:
    """Engineer features from raw service request data."""

    def __init__(self):
        """Initialize feature engineer."""
        self.feature_names: List[str] = []
        self.categorical_encodings: Dict = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit feature engineer and transform data.

        Args:
            df: DataFrame with service request data

        Returns:
            DataFrame with engineered features
        """
        features_df = df.copy()

        # Time-based features
        features_df = self._add_time_features(features_df)

        # Location features
        features_df = self._add_location_features(features_df)

        # Category features
        features_df, self.categorical_encodings = self._add_category_features(
            features_df, fit=True
        )

        # Weather features
        features_df = self._add_weather_features(features_df)

        # Interaction features
        features_df = self._add_interaction_features(features_df)

        # Store feature names
        self.feature_names = [col for col in features_df.columns
                            if col not in ['request_id', 'time_reported',
                                          'escalation_event', 'escalation_time',
                                          'actual_completion_time', 'status',
                                          'assigned_crew_id', 'priority_score',
                                          'estimated_duration', 'category',
                                          'weather_conditions', 'neighborhood',
                                          'date', 'synthetic_duration']]

        return features_df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted feature engineer.

        Args:
            df: DataFrame with service request data

        Returns:
            DataFrame with engineered features
        """
        features_df = df.copy()

        # Apply same transformations
        features_df = self._add_time_features(features_df)
        features_df = self._add_location_features(features_df)
        features_df, _ = self._add_category_features(
            features_df, fit=False, encodings=self.categorical_encodings
        )
        features_df = self._add_weather_features(features_df)
        features_df = self._add_interaction_features(features_df)

        # Ensure all trained features exist (fill missing with 0)
        for feature_name in self.feature_names:
            if feature_name not in features_df.columns:
                features_df[feature_name] = 0

        return features_df

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        df = df.copy()

        # Ensure datetime type
        df['time_reported'] = pd.to_datetime(df['time_reported'])

        # Extract components
        df['hour'] = df['time_reported'].dt.hour
        df['day_of_week'] = df['time_reported'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['month'] = df['time_reported'].dt.month

        # Cyclical encoding for hour (sin/cos to preserve circularity)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

        # Rush hour indicator (7-9 AM, 4-6 PM)
        df['is_rush_hour'] = (
            ((df['hour'] >= 7) & (df['hour'] <= 9)) |
            ((df['hour'] >= 16) & (df['hour'] <= 18))
        ).astype(int)

        # Business hours
        df['is_business_hours'] = (
            (df['hour'] >= 8) & (df['hour'] <= 17) & (df['day_of_week'] < 5)
        ).astype(int)

        return df

    def _add_location_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add location-based features."""
        df = df.copy()

        # Distance from city center (assuming center at mean lat/lon)
        center_lat = df['latitude'].mean()
        center_lon = df['longitude'].mean()

        df['distance_from_center'] = np.sqrt(
            (df['latitude'] - center_lat) ** 2 +
            (df['longitude'] - center_lon) ** 2
        )

        # Latitude and longitude as features
        df['lat_norm'] = (df['latitude'] - df['latitude'].min()) / (
            df['latitude'].max() - df['latitude'].min()
        )
        df['lon_norm'] = (df['longitude'] - df['longitude'].min()) / (
            df['longitude'].max() - df['longitude'].min()
        )

        return df

    def _add_category_features(
        self,
        df: pd.DataFrame,
        fit: bool = False,
        encodings: Dict = None
    ) -> tuple:
        """Add category-based features with one-hot encoding."""
        df = df.copy()

        if fit:
            # Create one-hot encoding
            category_dummies = pd.get_dummies(
                df['category'],
                prefix='category'
            )
            encodings = {'category_columns': list(category_dummies.columns)}
            df = pd.concat([df, category_dummies], axis=1)
        else:
            # Use existing encoding
            if encodings and 'category_columns' in encodings:
                for col in encodings['category_columns']:
                    category_value = col.replace('category_', '')
                    df[col] = (df['category'] == category_value).astype(int)

        # Add historical escalation rate (already in data)
        # This is category-specific and will be used as a feature

        # Neighborhood one-hot encoding
        if fit:
            neighborhood_dummies = pd.get_dummies(
                df['neighborhood'],
                prefix='neighborhood'
            )
            encodings['neighborhood_columns'] = list(neighborhood_dummies.columns)
            df = pd.concat([df, neighborhood_dummies], axis=1)
        else:
            if encodings and 'neighborhood_columns' in encodings:
                for col in encodings['neighborhood_columns']:
                    neighborhood_value = col.replace('neighborhood_', '')
                    df[col] = (df['neighborhood'] == neighborhood_value).astype(int)

        return df, encodings

    def _add_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add weather-based features."""
        df = df.copy()

        # One-hot encode weather
        weather_dummies = pd.get_dummies(
            df['weather_conditions'],
            prefix='weather'
        )
        df = pd.concat([df, weather_dummies], axis=1)

        return df

    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features."""
        df = df.copy()

        # Category × Weather interactions (for key combinations)
        # Pothole + Rain/Snow
        if 'category_pothole' in df.columns and 'weather_rain' in df.columns:
            df['pothole_rain_interaction'] = (
                df.get('category_pothole', 0) * df.get('weather_rain', 0)
            )
        if 'category_pothole' in df.columns and 'weather_snow' in df.columns:
            df['pothole_snow_interaction'] = (
                df.get('category_pothole', 0) * df.get('weather_snow', 0)
            )

        # Pothole + Winter months
        if 'category_pothole' in df.columns:
            df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
            df['pothole_winter_interaction'] = (
                df.get('category_pothole', 0) * df['is_winter']
            )

        # Traffic signal + Rush hour
        if 'category_traffic_signal' in df.columns:
            df['traffic_signal_rush_interaction'] = (
                df.get('category_traffic_signal', 0) * df.get('is_rush_hour', 0)
            )

        # Streetlight + Night time (after 6 PM or before 7 AM)
        if 'category_streetlight' in df.columns:
            df['is_night'] = ((df['hour'] < 7) | (df['hour'] >= 19)).astype(int)
            df['streetlight_night_interaction'] = (
                df.get('category_streetlight', 0) * df['is_night']
            )

        # Traffic signal + Night
        if 'category_traffic_signal' in df.columns:
            df['traffic_signal_night_interaction'] = (
                df.get('category_traffic_signal', 0) * df.get('is_night', 0)
            )

        # Severe weather interaction
        if 'weather_severe' in df.columns:
            df['severe_weather_any'] = df.get('weather_severe', 0)

        # Escalation rate × weather severity
        df['escalation_weather_interaction'] = (
            df['historical_escalation_rate'] *
            (df.get('weather_severe', 0) * 2 + df.get('weather_rain', 0) + df.get('weather_snow', 0))
        )

        return df

    def get_feature_names(self) -> List[str]:
        """Get list of feature names for model training."""
        return self.feature_names
