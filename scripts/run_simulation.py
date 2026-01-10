"""Run dispatch simulation comparing baseline vs AI optimizer."""

import os
import sys
from pathlib import Path
import pandas as pd
import networkx as nx
import joblib
from datetime import datetime, time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from apw_dte.data.schemas import ServiceRequest, Crew, Skill
from apw_dte.simulation.engine import run_comparative_simulation
from apw_dte.simulation.baseline import FIFODispatcher, PriorityDispatcher
from apw_dte.simulation.metrics import print_comparison_report
from apw_dte.optimization.dispatcher import ORToolsDispatcher


def load_crews(crews_df: pd.DataFrame) -> list:
    """Convert DataFrame to Crew objects."""
    crews = []
    for _, row in crews_df.iterrows():
        crew = Crew(
            crew_id=row['crew_id'],
            skills=set(Skill[s] for s in row['skills']),
            equipment=set(row['equipment']),
            shift_start=datetime.strptime(row['shift_start'], '%H:%M:%S').time(),
            shift_end=datetime.strptime(row['shift_end'], '%H:%M:%S').time(),
            current_location=tuple(row['current_location'])
        )
        crews.append(crew)
    return crews


def load_requests(requests_df: pd.DataFrame) -> list:
    """Convert DataFrame to ServiceRequest objects."""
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
    return requests


def main():
    """Run comparative simulation."""
    print("=" * 80)
    print("APW-DTE Dispatch Simulation")
    print("=" * 80)

    # Load data
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    models_dir = Path(__file__).parent.parent / "data" / "models"

    print("\n[1/5] Loading data...")
    road_network = nx.read_graphml(data_dir / "road_network.graphml")
    crews_df = pd.read_parquet(data_dir / "crews.parquet")
    requests_df = pd.read_parquet(data_dir / "service_requests.parquet")

    crews = load_crews(crews_df)
    all_requests = load_requests(requests_df)

    print(f"  ✓ Loaded {len(crews)} crews")
    print(f"  ✓ Loaded {len(all_requests)} service requests")
    print(f"  ✓ Loaded road network: {road_network.number_of_nodes()} nodes")

    # Load ML models
    print("\n[2/5] Loading ML models...")
    try:
        priority_scorer = joblib.load(models_dir / "priority_scorer.joblib")
        duration_estimator = joblib.load(models_dir / "duration_estimator.joblib")
        feature_engineer = joblib.load(models_dir / "feature_engineer.joblib")
        print("  ✓ Loaded ML models")

        ml_models = {
            'priority_scorer': priority_scorer,
            'duration_estimator': duration_estimator,
            'feature_engineer': feature_engineer
        }
    except FileNotFoundError:
        print("  ✗ ML models not found. Run train_models.py first.")
        print("  ✓ Continuing without ML predictions...")
        ml_models = None

    # Select simulation period (use first 7 days)
    start_date = requests_df['time_reported'].min().date()
    end_date = start_date + pd.Timedelta(days=7)

    start_time = datetime.combine(start_date, time(6, 0))  # Start at 6 AM
    end_time = datetime.combine(end_date, time(6, 0))  # End 7 days later

    # Filter requests to simulation period
    sim_requests = [
        r for r in all_requests
        if start_time <= r.time_reported < end_time
    ]

    print(f"\n[3/5] Simulation setup:")
    print(f"  Start: {start_time}")
    print(f"  End: {end_time}")
    print(f"  Requests: {len(sim_requests)}")

    # Initialize dispatchers
    print("\n[4/5] Initializing dispatchers...")
    baseline_dispatcher = FIFODispatcher(road_network=road_network)
    ai_dispatcher = ORToolsDispatcher(
        road_network=road_network,
        priority_weight=10.0,
        search_time_limit=30
    )
    print("  ✓ FIFO baseline dispatcher")
    print("  ✓ OR-Tools AI optimizer")

    # Run simulation
    print("\n[5/5] Running comparative simulation...")
    results = run_comparative_simulation(
        dispatcher_baseline=baseline_dispatcher,
        dispatcher_ai=ai_dispatcher,
        requests=sim_requests,
        crews=crews,
        start_time=start_time,
        end_time=end_time,
        road_network=road_network,
        ml_models=ml_models
    )

    # Print comparison
    print("\n")
    print_comparison_report(
        baseline_name="FIFO Baseline",
        ai_name="OR-Tools Optimizer",
        baseline_metrics=results['baseline'],
        ai_metrics=results['ai']
    )

    # Save results
    output_dir = Path(__file__).parent.parent / "data" / "simulation_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame({
        'metric': list(results['baseline'].to_dict().keys()),
        'baseline': list(results['baseline'].to_dict().values()),
        'ai': list(results['ai'].to_dict().values())
    })

    output_path = output_dir / f"comparison_{start_date.strftime('%Y%m%d')}.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\n✓ Results saved to {output_path}")


if __name__ == "__main__":
    main()
