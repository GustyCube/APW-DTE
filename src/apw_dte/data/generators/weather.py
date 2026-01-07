"""Generate synthetic weather conditions."""

import numpy as np
from datetime import datetime
from ..schemas import WeatherCondition


class WeatherGenerator:
    """Generates realistic weather patterns."""

    def __init__(self, seed: int = 42):
        """
        Initialize weather generator.

        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(seed)

    def generate_for_datetime(self, dt: datetime) -> WeatherCondition:
        """
        Generate weather condition for a specific datetime.

        Args:
            dt: Datetime to generate weather for

        Returns:
            Weather condition
        """
        # Base probabilities
        month = dt.month

        # Winter months (Dec, Jan, Feb) have more snow
        if month in [12, 1, 2]:
            probs = {
                WeatherCondition.CLEAR: 0.55,
                WeatherCondition.RAIN: 0.15,
                WeatherCondition.SNOW: 0.25,
                WeatherCondition.SEVERE: 0.05
            }
        # Spring/Fall (Mar, Apr, May, Sep, Oct, Nov) have more rain
        elif month in [3, 4, 5, 9, 10, 11]:
            probs = {
                WeatherCondition.CLEAR: 0.65,
                WeatherCondition.RAIN: 0.25,
                WeatherCondition.SNOW: 0.05,
                WeatherCondition.SEVERE: 0.05
            }
        # Summer (Jun, Jul, Aug) mostly clear
        else:
            probs = {
                WeatherCondition.CLEAR: 0.80,
                WeatherCondition.RAIN: 0.13,
                WeatherCondition.SNOW: 0.02,
                WeatherCondition.SEVERE: 0.05
            }

        # Sample weather condition
        conditions = list(probs.keys())
        probabilities = list(probs.values())

        # Return the actual enum, not a numpy string
        return conditions[self.rng.choice(len(conditions), p=probabilities)]
