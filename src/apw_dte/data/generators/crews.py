"""Generate synthetic crew data."""

import numpy as np
from datetime import time
from typing import List, Tuple
import uuid

from ..schemas import Crew, Skill, Equipment


class CrewGenerator:
    """Generates realistic crew data."""

    def __init__(
        self,
        city_bounds: Tuple[Tuple[float, float], Tuple[float, float]] = None,
        seed: int = 42
    ):
        """
        Initialize crew generator.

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

        # Depot locations (where crews start their shifts)
        lat_min, lat_max = self.city_bounds[0]
        lon_min, lon_max = self.city_bounds[1]
        lat_range = lat_max - lat_min
        lon_range = lon_max - lon_min

        self.depot_locations = [
            # Central depot
            (lat_min + 0.5 * lat_range, lon_min + 0.5 * lon_range),
            # North depot
            (lat_min + 0.8 * lat_range, lon_min + 0.5 * lon_range),
            # South depot
            (lat_min + 0.2 * lat_range, lon_min + 0.5 * lon_range),
        ]

    def generate(self, num_crews: int = 10) -> List[Crew]:
        """
        Generate crew data.

        Args:
            num_crews: Number of crews to generate

        Returns:
            List of Crew objects
        """
        crews = []

        # Define crew types with their skills and equipment
        crew_types = [
            {
                "name": "electrical",
                "skills": {Skill.ELECTRICAL, Skill.GENERAL_MAINTENANCE},
                "equipment": {Equipment.TRUCK, Equipment.AERIAL_LIFT},
                "count": 3
            },
            {
                "name": "asphalt",
                "skills": {Skill.ASPHALT, Skill.GENERAL_MAINTENANCE},
                "equipment": {Equipment.TRUCK, Equipment.ASPHALT_PATCHER, Equipment.TRAFFIC_CONES},
                "count": 4
            },
            {
                "name": "general",
                "skills": {Skill.GENERAL_MAINTENANCE, Skill.SIGNAGE},
                "equipment": {Equipment.TRUCK, Equipment.PAINTING_EQUIPMENT, Equipment.TRAFFIC_CONES},
                "count": max(1, num_crews - 7)
            }
        ]

        crew_idx = 0
        for crew_type in crew_types:
            for _ in range(min(crew_type["count"], num_crews - crew_idx)):
                # Select depot
                depot = self.depot_locations[self.rng.integers(0, len(self.depot_locations))]

                # Determine shift
                shift_type = self.rng.choice(["morning", "midday", "afternoon"])
                if shift_type == "morning":
                    shift_start = time(8, 0)
                    shift_end = time(16, 0)
                elif shift_type == "midday":
                    shift_start = time(10, 0)
                    shift_end = time(18, 0)
                else:  # afternoon
                    shift_start = time(12, 0)
                    shift_end = time(20, 0)

                crew = Crew(
                    crew_id=f"crew_{crew_idx:03d}",
                    current_location=depot,
                    skills=crew_type["skills"].copy(),
                    equipment=crew_type["equipment"].copy(),
                    shift_start=shift_start,
                    shift_end=shift_end,
                    status="available"
                )

                crews.append(crew)
                crew_idx += 1

                if crew_idx >= num_crews:
                    break

            if crew_idx >= num_crews:
                break

        return crews
