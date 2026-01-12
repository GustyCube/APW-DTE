"""Unit tests for Pydantic data schemas."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pytest
from datetime import datetime, time
from apw_dte.data.schemas import (
    ServiceRequest,
    Crew,
    Skill,
    Equipment,
    RequestCategory,
    WeatherCondition
)


def test_service_request_creation():
    """Test creating a valid ServiceRequest."""
    request = ServiceRequest(
        request_id="test_001",
        category=RequestCategory.POTHOLE,
        latitude=40.0,
        longitude=-75.0,
        time_reported=datetime(2024, 1, 1, 10, 30),
        neighborhood="Downtown",
        historical_escalation_rate=0.3,
        weather_conditions=WeatherCondition.CLEAR
    )

    assert request.request_id == "test_001"
    assert request.category == RequestCategory.POTHOLE
    assert request.latitude == 40.0
    assert request.status == "pending"
    assert request.escalation_event is False


def test_service_request_invalid_latitude():
    """Test that invalid latitude raises validation error."""
    with pytest.raises(Exception):  # Pydantic ValidationError
        ServiceRequest(
            request_id="test_002",
            category=RequestCategory.POTHOLE,
            latitude=100.0,  # Invalid: > 90
            longitude=-75.0,
            time_reported=datetime(2024, 1, 1, 10, 30),
            neighborhood="Downtown",
            historical_escalation_rate=0.3,
            weather_conditions=WeatherCondition.CLEAR
        )


def test_crew_creation():
    """Test creating a valid Crew."""
    crew = Crew(
        crew_id="crew_001",
        skills={Skill.ELECTRICAL, Skill.GENERAL_MAINTENANCE},
        equipment={Equipment.TRUCK, Equipment.AERIAL_LIFT},
        shift_start=time(8, 0),
        shift_end=time(16, 0),
        current_location=(40.0, -75.0)
    )

    assert crew.crew_id == "crew_001"
    assert Skill.ELECTRICAL in crew.skills
    assert len(crew.skills) == 2
    assert crew.shift_start == time(8, 0)


def test_skill_enum_values():
    """Test Skill enum has expected values."""
    assert Skill.ELECTRICAL.value == "electrical"
    assert Skill.ASPHALT.value == "asphalt"
    assert Skill.GENERAL_MAINTENANCE.value == "general_maintenance"


def test_request_category_enum():
    """Test RequestCategory enum has expected values."""
    assert RequestCategory.POTHOLE.value == "pothole"
    assert RequestCategory.STREETLIGHT.value == "streetlight"
    assert RequestCategory.TRAFFIC_SIGNAL.value == "traffic_signal"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
