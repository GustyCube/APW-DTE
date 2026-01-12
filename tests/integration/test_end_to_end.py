"""End-to-end integration tests for the full simulation pipeline."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pandas as pd
import networkx as nx
import joblib
from datetime import datetime, time, timedelta

from apw_dte.data.schemas import ServiceRequest, Crew, Skill
from apw_dte.simulation.engine import SimulationEngine, run_comparative_simulation
from apw_dte.simulation.baseline import FIFODispatcher, PriorityDispatcher
from apw_dte.optimization.dispatcher import ORToolsDispatcher
from apw_dte.simulation.metrics import calculate_metrics


def load_test_data():
    """Load test data."""
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / "data" / "raw"

    # Load road network
    road_network = nx.read_graphml(data_dir / "road_network.graphml")

    # Load crews
    crews_df = pd.read_parquet(data_dir / "crews.parquet")
    crews = []
    for _, row in crews_df.iterrows():
        crew = Crew(
            crew_id=row['crew_id'],
            skills=set(Skill[s.upper()] for s in row['skills']),
            equipment=set(row['equipment']),
            shift_start=datetime.strptime(row['shift_start'], '%H:%M:%S').time(),
            shift_end=datetime.strptime(row['shift_end'], '%H:%M:%S').time(),
            current_location=tuple(row['current_location'])
        )
        crews.append(crew)

    # Load requests
    requests_df = pd.read_parquet(data_dir / "service_requests.parquet")
    requests = []
    for _, row in requests_df.iterrows():
        request = ServiceRequest(
            request_id=row['request_id'],
            category=row['category'],
            latitude=row['latitude'],
            longitude=row['longitude'],
            time_reported=row['time_reported'],
            neighborhood=row['neighborhood'],
            historical_escalation_rate=row['historical_escalation_rate'],
            weather_conditions=row['weather_conditions'],
            escalation_event=row['escalation_event']
        )
        requests.append(request)

    return road_network, crews, requests


def test_simulation_engine_basic():
    """Test that simulation engine runs without errors."""
    print("\n[Test 1/4] Testing basic simulation engine...")

    road_network, crews, all_requests = load_test_data()

    # Use just 1 day of data for speed
    start_time = all_requests[0].time_reported.replace(hour=6, minute=0, second=0)
    end_time = start_time + timedelta(days=1)

    test_requests = [
        r for r in all_requests
        if start_time <= r.time_reported < end_time
    ]

    print(f"  Testing with {len(test_requests)} requests over 1 day")

    # Test FIFO dispatcher
    dispatcher = FIFODispatcher(road_network=road_network)
    engine = SimulationEngine(
        dispatcher=dispatcher,
        crews=crews[:5],  # Use 5 crews for speed
        start_time=start_time,
        end_time=end_time,
        road_network=road_network,
        reoptimize_interval_minutes=60,
        time_step_minutes=10
    )

    engine.load_requests(test_requests[:50])  # Limit to 50 requests for speed
    metrics = engine.run()

    assert metrics.total_requests > 0, "Should have requests"
    assert metrics.completed_requests >= 0, "Completed count should be non-negative"
    print(f"  ✓ Completed {metrics.completed_requests}/{metrics.total_requests} requests")


def test_environment_get_metrics():
    """Test that environment.get_metrics() returns all expected keys."""
    print("\n[Test 2/4] Testing environment metrics...")

    road_network, crews, all_requests = load_test_data()

    from apw_dte.simulation.environment import SimulationEnvironment

    env = SimulationEnvironment(
        crews=crews[:3],
        start_time=datetime(2024, 1, 1, 6, 0),
        road_network=road_network
    )

    # Add a request
    env.add_requests([all_requests[0]])

    # Get metrics
    metrics = env.get_metrics()

    # Check all expected keys exist
    expected_keys = [
        'total_completed',
        'total_pending',
        'total_in_progress',
        'avg_wait_time',
        'median_wait_time',
        'avg_completion_time',
        'median_completion_time',
        'total_travel_time',
        'total_service_time',
        'crew_utilization'
    ]

    for key in expected_keys:
        assert key in metrics, f"Missing key: {key}"

    print(f"  ✓ All {len(expected_keys)} metric keys present")


def test_ortools_with_road_network():
    """Test OR-Tools dispatcher with actual road network."""
    print("\n[Test 3/4] Testing OR-Tools with road network...")

    road_network, crews, all_requests = load_test_data()

    # Get a few requests
    test_requests = all_requests[:10]
    test_crews = crews[:3]

    dispatcher = ORToolsDispatcher(
        road_network=road_network,
        priority_weight=10.0,
        search_time_limit=5
    )

    assignments = dispatcher.optimize(
        requests=test_requests,
        crews=test_crews,
        current_time=datetime.now(),
        predicted_durations=None
    )

    assert isinstance(assignments, dict), "Should return dict"
    assert len(assignments) == len(test_crews), "Should have assignment for each crew"

    total_assigned = sum(len(v) for v in assignments.values())
    print(f"  ✓ Assigned {total_assigned}/{len(test_requests)} requests")


def test_comparative_simulation():
    """Test full comparative simulation."""
    print("\n[Test 4/4] Testing comparative simulation...")

    road_network, crews, all_requests = load_test_data()

    # Use 1 day, limited requests
    start_time = all_requests[0].time_reported.replace(hour=6, minute=0, second=0)
    end_time = start_time + timedelta(days=1)

    test_requests = [
        r for r in all_requests
        if start_time <= r.time_reported < end_time
    ][:100]  # Limit to 100 requests

    baseline = FIFODispatcher(road_network=road_network)
    ai = ORToolsDispatcher(road_network=road_network, search_time_limit=5)

    results = run_comparative_simulation(
        dispatcher_baseline=baseline,
        dispatcher_ai=ai,
        requests=test_requests,
        crews=crews[:5],
        start_time=start_time,
        end_time=end_time,
        road_network=road_network,
        ml_models=None
    )

    assert 'baseline' in results, "Should have baseline results"
    assert 'ai' in results, "Should have AI results"

    baseline_metrics = results['baseline']
    ai_metrics = results['ai']

    assert baseline_metrics.total_requests > 0, "Baseline should process requests"
    assert ai_metrics.total_requests > 0, "AI should process requests"

    print(f"  ✓ Baseline: {baseline_metrics.completed_requests} completed")
    print(f"  ✓ AI: {ai_metrics.completed_requests} completed")


def main():
    """Run all integration tests."""
    print("=" * 60)
    print("Running Integration Tests")
    print("=" * 60)

    test_simulation_engine_basic()
    test_environment_get_metrics()
    test_ortools_with_road_network()
    test_comparative_simulation()

    print("\n" + "=" * 60)
    print("✓ All integration tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
