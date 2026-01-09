"""Generate synthetic service requests."""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Tuple
import uuid

from ..schemas import ServiceRequest, RequestCategory, WeatherCondition
from .weather import WeatherGenerator


class ServiceRequestGenerator:
    """Generates realistic service requests."""

    def __init__(
        self,
        city_bounds: Tuple[Tuple[float, float], Tuple[float, float]] = None,
        seed: int = 42
    ):
        """
        Initialize service request generator.

        Args:
            city_bounds: ((min_lat, max_lat), (min_lon, max_lon))
            seed: Random seed for reproducibility
        """
        if city_bounds is None:
            # Default: 10km x 10km centered at (40.0, -75.0)
            self.city_bounds = ((39.95, 40.05), (-75.06, -74.94))
        else:
            self.city_bounds = city_bounds

        self.rng = np.random.default_rng(seed)
        self.weather_gen = WeatherGenerator(seed=seed + 1)

        # Define points of interest (schools, hospitals, downtown)
        lat_min, lat_max = self.city_bounds[0]
        lon_min, lon_max = self.city_bounds[1]
        lat_range = lat_max - lat_min
        lon_range = lon_max - lon_min

        self.poi_locations = [
            # Downtown area (center)
            (lat_min + 0.5 * lat_range, lon_min + 0.5 * lon_range),
            # Schools
            (lat_min + 0.3 * lat_range, lon_min + 0.3 * lon_range),
            (lat_min + 0.7 * lat_range, lon_min + 0.3 * lon_range),
            (lat_min + 0.3 * lat_range, lon_min + 0.7 * lon_range),
            (lat_min + 0.7 * lat_range, lon_min + 0.7 * lon_range),
            # Hospitals
            (lat_min + 0.4 * lat_range, lon_min + 0.6 * lon_range),
            (lat_min + 0.6 * lat_range, lon_min + 0.4 * lon_range),
        ]

        # Neighborhoods
        self.neighborhoods = [
            "Downtown",
            "North End",
            "South Side",
            "West District",
            "East Quarter"
        ]

    def generate(
        self,
        num_days: int = 30,
        requests_per_day: int = 250
    ) -> pd.DataFrame:
        """
        Generate service requests over multiple days.

        Args:
            num_days: Number of days to simulate
            requests_per_day: Average requests per day

        Returns:
            DataFrame with service requests
        """
        requests = []
        start_date = datetime(2026, 1, 1, 0, 0, 0)

        for day in range(num_days):
            current_date = start_date + timedelta(days=day)
            day_requests = self._generate_day(current_date, requests_per_day)
            requests.extend(day_requests)

        # Convert to DataFrame
        df = pd.DataFrame([req.model_dump() for req in requests])
        return df

    def _generate_day(
        self,
        date: datetime,
        avg_requests: int
    ) -> List[ServiceRequest]:
        """Generate requests for a single day."""
        # Actual number varies around average
        num_requests = int(self.rng.normal(avg_requests, avg_requests * 0.15))
        num_requests = max(50, num_requests)  # At least 50 per day

        requests = []

        for _ in range(num_requests):
            # Sample time during the day (more requests during business hours)
            hour = self._sample_hour()
            minute = self.rng.integers(0, 60)
            request_time = date.replace(hour=hour, minute=minute)

            # Generate weather for this time
            weather = self.weather_gen.generate_for_datetime(request_time)

            # Sample category (weather affects distribution)
            category = self._sample_category(weather, request_time.month)

            # Sample location (60% clustered near POIs, 40% random)
            location = self._sample_location()

            # Determine neighborhood
            neighborhood = self._get_neighborhood(location)

            # Check if near school (within 0.02 degrees of a school POI)
            is_near_school = any(
                abs(location[0] - poi[0]) < 0.02 and abs(location[1] - poi[1]) < 0.02
                for poi in self.poi_locations[1:5]  # Schools are indices 1-4
            )

            # Get historical escalation rate for this category/weather combo
            escalation_rate = self._get_escalation_rate(
                category, weather, hour, is_near_school, request_time.month
            )

            # Determine if this request will escalate (deterministic based on rate)
            escalation_event = self.rng.random() < escalation_rate
            escalation_time = None
            if escalation_event:
                # Escalation happens within 2-8 hours if not addressed
                escalation_delay_hours = self.rng.uniform(2, 8)
                escalation_time = request_time + timedelta(hours=escalation_delay_hours)

            request = ServiceRequest(
                request_id=str(uuid.uuid4()),
                category=category,
                latitude=location[0],
                longitude=location[1],
                time_reported=request_time,
                neighborhood=neighborhood,
                historical_escalation_rate=escalation_rate,
                weather_conditions=weather,
                escalation_event=escalation_event,
                escalation_time=escalation_time,
                status="pending"
            )

            requests.append(request)

        # Sort by time
        requests.sort(key=lambda r: r.time_reported)

        return requests

    def _sample_hour(self) -> int:
        """Sample hour of day with realistic distribution."""
        # More requests during business hours (7 AM - 6 PM)
        probs = [0.01] * 6 + [0.05] * 2 + [0.08] * 10 + [0.03] * 6
        probs = np.array(probs) / sum(probs)
        return self.rng.choice(range(24), p=probs)

    def _sample_category(
        self,
        weather: WeatherCondition,
        month: int
    ) -> RequestCategory:
        """Sample request category based on weather and season."""
        # Base distribution
        probs = {
            RequestCategory.POTHOLE: 0.35,
            RequestCategory.STREETLIGHT: 0.20,
            RequestCategory.SIGN_DAMAGE: 0.15,
            RequestCategory.DEBRIS: 0.15,
            RequestCategory.GRAFFITI: 0.10,
            RequestCategory.TRAFFIC_SIGNAL: 0.05
        }

        # Winter and wet weather increase potholes
        if month in [12, 1, 2] or weather in [WeatherCondition.RAIN, WeatherCondition.SNOW]:
            probs[RequestCategory.POTHOLE] *= 1.5

        # Severe weather increases debris
        if weather == WeatherCondition.SEVERE:
            probs[RequestCategory.DEBRIS] *= 2.0
            probs[RequestCategory.SIGN_DAMAGE] *= 1.5

        # Normalize probabilities
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}

        categories = list(probs.keys())
        probabilities = list(probs.values())

        # Return the actual enum, not a numpy string
        return categories[self.rng.choice(len(categories), p=probabilities)]

    def _sample_location(self) -> Tuple[float, float]:
        """Sample location (clustered or random)."""
        lat_min, lat_max = self.city_bounds[0]
        lon_min, lon_max = self.city_bounds[1]

        if self.rng.random() < 0.6:
            # Cluster near POI
            poi = self.poi_locations[self.rng.integers(0, len(self.poi_locations))]
            # Add noise
            lat = poi[0] + self.rng.normal(0, 0.01)
            lon = poi[1] + self.rng.normal(0, 0.01)
        else:
            # Random location
            lat = self.rng.uniform(lat_min, lat_max)
            lon = self.rng.uniform(lon_min, lon_max)

        # Clamp to bounds
        lat = max(lat_min, min(lat_max, lat))
        lon = max(lon_min, min(lon_max, lon))

        return (round(lat, 6), round(lon, 6))

    def _get_neighborhood(self, location: Tuple[float, float]) -> str:
        """Determine neighborhood from location."""
        lat, lon = location
        lat_min, lat_max = self.city_bounds[0]
        lon_min, lon_max = self.city_bounds[1]

        # Normalize to 0-1
        lat_norm = (lat - lat_min) / (lat_max - lat_min)
        lon_norm = (lon - lon_min) / (lon_max - lon_min)

        # Simple grid-based neighborhood assignment
        if lat_norm >= 0.45 and lat_norm <= 0.55 and lon_norm >= 0.45 and lon_norm <= 0.55:
            return "Downtown"
        elif lat_norm > 0.5:
            return "North End"
        elif lat_norm < 0.5 and lon_norm < 0.5:
            return "South Side"
        elif lon_norm < 0.5:
            return "West District"
        else:
            return "East Quarter"

    def _get_escalation_rate(
        self,
        category: RequestCategory,
        weather: WeatherCondition,
        hour: int = 12,
        is_near_school: bool = False,
        month: int = 6
    ) -> float:
        """Get historical escalation rate for category/weather combo with realistic patterns."""
        # Base escalation rates by category
        base_rates = {
            RequestCategory.POTHOLE: 0.30,
            RequestCategory.STREETLIGHT: 0.18,
            RequestCategory.SIGN_DAMAGE: 0.12,
            RequestCategory.DEBRIS: 0.22,
            RequestCategory.GRAFFITI: 0.06,
            RequestCategory.TRAFFIC_SIGNAL: 0.40
        }

        rate = base_rates[category]

        # Weather modifiers (strong signal)
        if weather == WeatherCondition.SEVERE:
            rate *= 2.0
        elif weather in [WeatherCondition.RAIN, WeatherCondition.SNOW]:
            rate *= 1.4

        # Time of day matters (safety-critical issues at night)
        if category in [RequestCategory.STREETLIGHT, RequestCategory.TRAFFIC_SIGNAL]:
            if hour < 7 or hour >= 19:  # Night time
                rate *= 1.6

        # Potholes worse in winter
        if category == RequestCategory.POTHOLE and month in [12, 1, 2]:
            rate *= 1.5

        # Traffic signals near schools during school hours
        if category == RequestCategory.TRAFFIC_SIGNAL and is_near_school:
            if 7 <= hour <= 9 or 14 <= hour <= 16:  # School commute times
                rate *= 1.8

        # Rush hour for traffic-related
        if category in [RequestCategory.POTHOLE, RequestCategory.TRAFFIC_SIGNAL]:
            if (7 <= hour <= 9) or (16 <= hour <= 18):
                rate *= 1.3

        # Clamp to [0, 1]
        return max(0.0, min(1.0, rate))
