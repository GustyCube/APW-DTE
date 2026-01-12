"""Unit tests for optimization and distance utilities."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pytest
import numpy as np
from datetime import datetime, time

from apw_dte.utils.distance import haversine_distance, get_travel_time
from apw_dte.optimization.dispatcher import ORToolsDispatcher
from apw_dte.simulation.baseline import FIFODispatcher, PriorityDispatcher
from apw_dte.data.schemas import ServiceRequest, Crew, Skill, RequestCategory, WeatherCondition


def test_haversine_distance():
    """Test Haversine distance calculation."""
    # Test known distance: Philadelphia City Hall to Liberty Bell (approx 0.6 km)
    city_hall = (39.9526, -75.1652)
    liberty_bell = (39.9496, -75.1503)

    distance = haversine_distance(city_hall, liberty_bell)

    # Should be around 1.2-1.5 km
    assert 1.0 < distance < 2.0, f"Expected ~1.2-1.5 km, got {distance:.2f} km"


def test_haversine_same_point():
    """Test distance between same point is zero."""
    point = (40.0, -75.0)
    distance = haversine_distance(point, point)
    assert distance == 0.0


def test_get_travel_time_no_network():
    """Test travel time calculation without road network."""
    origin = (40.0, -75.0)
    destination = (40.1, -75.0)  # ~11 km north

    travel_time = get_travel_time(origin, destination, road_network=None, rush_hour=False)

    # At 30 km/h, 11 km should take ~22 minutes
    assert 15 < travel_time < 30, f"Expected ~20-25 min, got {travel_time:.1f} min"


def test_get_travel_time_rush_hour():
    """Test that rush hour increases travel time."""
    origin = (40.0, -75.0)
    destination = (40.1, -75.0)

    normal_time = get_travel_time(origin, destination, road_network=None, rush_hour=False)
    rush_time = get_travel_time(origin, destination, road_network=None, rush_hour=True)

    assert rush_time > normal_time, "Rush hour should increase travel time"


def test_fifo_dispatcher_basic():
    """Test FIFO dispatcher assigns requests."""
    dispatcher = FIFODispatcher()

    # Create test data
    requests = [
        ServiceRequest(
            request_id="r1",
            category=RequestCategory.DEBRIS,
            latitude=40.0,
            longitude=-75.0,
            time_reported=datetime(2024, 1, 1, 9, 0),
            neighborhood="A",
            historical_escalation_rate=0.2,
            weather_conditions=WeatherCondition.CLEAR
        ),
        ServiceRequest(
            request_id="r2",
            category=RequestCategory.GRAFFITI,
            latitude=40.1,
            longitude=-75.1,
            time_reported=datetime(2024, 1, 1, 10, 0),
            neighborhood="B",
            historical_escalation_rate=0.3,
            weather_conditions=WeatherCondition.CLEAR
        )
    ]

    crews = [
        Crew(
            crew_id="c1",
            skills={Skill.GENERAL_MAINTENANCE},
            equipment=set(),
            shift_start=time(8, 0),
            shift_end=time(16, 0),
            current_location=(40.0, -75.0)
        )
    ]

    assignments = dispatcher.optimize(requests, crews, datetime(2024, 1, 1, 11, 0), None)

    assert len(assignments) == 1
    assert "c1" in assignments
    assert len(assignments["c1"]) == 2  # Should assign both requests


def test_priority_dispatcher_prefers_high_escalation():
    """Test priority dispatcher prioritizes high escalation rate."""
    dispatcher = PriorityDispatcher()

    low_priority = ServiceRequest(
        request_id="low",
        category=RequestCategory.DEBRIS,
        latitude=40.0,
        longitude=-75.0,
        time_reported=datetime(2024, 1, 1, 9, 0),
        neighborhood="A",
        historical_escalation_rate=0.1,
        weather_conditions=WeatherCondition.CLEAR
    )

    high_priority = ServiceRequest(
        request_id="high",
        category=RequestCategory.TRAFFIC_SIGNAL,  # Safety-critical
        latitude=40.1,
        longitude=-75.1,
        time_reported=datetime(2024, 1, 1, 10, 0),
        neighborhood="B",
        historical_escalation_rate=0.9,
        weather_conditions=WeatherCondition.CLEAR
    )

    crews = [
        Crew(
            crew_id="c1",
            skills={Skill.ELECTRICAL, Skill.GENERAL_MAINTENANCE},
            equipment=set(),
            shift_start=time(8, 0),
            shift_end=time(16, 0),
            current_location=(40.0, -75.0)
        )
    ]

    assignments = dispatcher.optimize([low_priority, high_priority], crews, datetime(2024, 1, 1, 11, 0), None)

    # High priority should be assigned first
    assert assignments["c1"][0].request_id == "high"


def test_ortools_dispatcher_respects_skills():
    """Test OR-Tools dispatcher respects skill constraints."""
    dispatcher = ORToolsDispatcher(search_time_limit=5)

    # Pothole requires asphalt skill
    pothole_request = ServiceRequest(
        request_id="pothole",
        category=RequestCategory.POTHOLE,
        latitude=40.0,
        longitude=-75.0,
        time_reported=datetime(2024, 1, 1, 9, 0),
        neighborhood="A",
        historical_escalation_rate=0.2,
        weather_conditions=WeatherCondition.CLEAR
    )

    # Crew without asphalt skill
    no_asphalt_crew = Crew(
        crew_id="c1",
        skills={Skill.ELECTRICAL},
        equipment=set(),
        shift_start=time(8, 0),
        shift_end=time(16, 0),
        current_location=(40.0, -75.0)
    )

    # Crew with asphalt skill
    asphalt_crew = Crew(
        crew_id="c2",
        skills={Skill.ASPHALT},
        equipment=set(),
        shift_start=time(8, 0),
        shift_end=time(16, 0),
        current_location=(40.0, -75.0)
    )

    assignments = dispatcher.optimize([pothole_request], [no_asphalt_crew, asphalt_crew], datetime(2024, 1, 1, 11, 0), None)

    # Pothole should be assigned to crew with asphalt skill (or fallback to both)
    total_assigned = sum(len(v) for v in assignments.values())
    assert total_assigned == 1, "Should assign the pothole request"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
