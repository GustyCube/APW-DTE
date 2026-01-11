"""Test simulation components."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
from datetime import datetime

from apw_dte.data.schemas import ServiceRequest, Crew, Skill
from apw_dte.simulation.baseline import FIFODispatcher
from apw_dte.optimization.dispatcher import ORToolsDispatcher


def test_crew_loading():
    """Test loading crew data."""
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    crews_df = pd.read_parquet(data_dir / "crews.parquet")

    crew = Crew(
        crew_id=crews_df.iloc[0]['crew_id'],
        skills=set(Skill[s.upper()] for s in crews_df.iloc[0]['skills']),
        equipment=set(crews_df.iloc[0]['equipment']),
        shift_start=datetime.strptime(crews_df.iloc[0]['shift_start'], '%H:%M:%S').time(),
        shift_end=datetime.strptime(crews_df.iloc[0]['shift_end'], '%H:%M:%S').time(),
        current_location=tuple(crews_df.iloc[0]['current_location'])
    )
    print(f"✓ Crew loaded: {crew.crew_id} with skills {crew.skills}")
    return crew


def test_request_loading(crew_skills):
    """Test loading request data that matches crew skills."""
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    requests_df = pd.read_parquet(data_dir / "service_requests.parquet")

    # Find a request that matches crew skills
    # Crew has electrical -> find streetlight or traffic_signal
    # Or use debris/graffiti which need general_maintenance
    matching_categories = ['streetlight', 'traffic_signal', 'debris', 'graffiti']
    matching_request = requests_df[requests_df['category'].isin(matching_categories)].iloc[0]

    request = ServiceRequest(
        request_id=matching_request['request_id'],
        category=matching_request['category'],
        latitude=matching_request['latitude'],
        longitude=matching_request['longitude'],
        time_reported=matching_request['time_reported'],
        neighborhood=matching_request['neighborhood'],
        historical_escalation_rate=matching_request['historical_escalation_rate'],
        weather_conditions=matching_request['weather_conditions'],
        escalation_event=matching_request['escalation_event']
    )
    print(f"✓ Request loaded: {request.request_id} ({request.category})")
    return request


def test_fifo_dispatcher(request, crew):
    """Test FIFO dispatcher."""
    fifo = FIFODispatcher()
    assignments = fifo.optimize([request], [crew], datetime.now(), None)
    num_assigned = sum(len(v) for v in assignments.values())
    print(f"✓ FIFO dispatcher: {num_assigned} requests assigned")
    assert num_assigned > 0, "FIFO should assign at least one request"


def test_ortools_dispatcher(request, crew):
    """Test OR-Tools dispatcher."""
    ai = ORToolsDispatcher(search_time_limit=5)
    assignments = ai.optimize([request], [crew], datetime.now(), None)
    num_assigned = sum(len(v) for v in assignments.values())
    print(f"✓ OR-Tools dispatcher: {num_assigned} requests assigned")
    assert num_assigned > 0, "OR-Tools should assign at least one request"


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing Simulation Components")
    print("=" * 60)

    print("\n[1/4] Testing crew loading...")
    crew = test_crew_loading()

    print("\n[2/4] Testing request loading...")
    request = test_request_loading(crew.skills)

    print("\n[3/4] Testing FIFO dispatcher...")
    test_fifo_dispatcher(request, crew)

    print("\n[4/4] Testing OR-Tools dispatcher...")
    test_ortools_dispatcher(request, crew)

    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
