"""Generate synthetic dataset for APW-DTE."""

import os
import sys
from pathlib import Path
import networkx as nx

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from apw_dte.data.generators.road_network import RoadNetworkGenerator
from apw_dte.data.generators.service_requests import ServiceRequestGenerator
from apw_dte.data.generators.crews import CrewGenerator


def main():
    """Generate complete synthetic dataset."""
    print("=" * 60)
    print("APW-DTE Synthetic Data Generation")
    print("=" * 60)

    # Create output directories
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Define city bounds
    city_bounds = ((39.95, 40.05), (-75.06, -74.94))

    # 1. Generate road network
    print("\n[1/3] Generating road network...")
    network_gen = RoadNetworkGenerator(
        city_size_km=10.0,
        grid_spacing_km=0.5,
        seed=42
    )
    road_network = network_gen.generate()

    # Save road network
    network_path = data_dir / "road_network.graphml"
    nx.write_graphml(road_network, network_path)
    print(f"  ✓ Road network saved: {network_path}")
    print(f"    - Nodes: {road_network.number_of_nodes()}")
    print(f"    - Edges: {road_network.number_of_edges()}")

    # 2. Generate service requests
    print("\n[2/3] Generating service requests...")
    request_gen = ServiceRequestGenerator(
        city_bounds=city_bounds,
        seed=42
    )
    requests_df = request_gen.generate(
        num_days=60,
        requests_per_day=250
    )

    # Save service requests
    requests_path = data_dir / "service_requests.parquet"
    requests_df.to_parquet(requests_path, index=False)
    print(f"  ✓ Service requests saved: {requests_path}")
    print(f"    - Total requests: {len(requests_df)}")
    print(f"    - Date range: {requests_df['time_reported'].min()} to {requests_df['time_reported'].max()}")
    print(f"    - Categories: {requests_df['category'].value_counts().to_dict()}")
    print(f"    - Escalation events: {requests_df['escalation_event'].sum()} ({requests_df['escalation_event'].mean()*100:.1f}%)")

    # 3. Generate crew data
    print("\n[3/3] Generating crew data...")
    crew_gen = CrewGenerator(
        city_bounds=city_bounds,
        seed=42
    )
    crews = crew_gen.generate(num_crews=10)

    # Convert to DataFrame
    import pandas as pd
    crews_data = []
    for crew in crews:
        crew_dict = crew.model_dump()
        # Convert sets to lists for storage
        crew_dict['skills'] = list(crew_dict['skills'])
        crew_dict['equipment'] = list(crew_dict['equipment'])
        # Convert time objects to strings
        crew_dict['shift_start'] = crew_dict['shift_start'].strftime('%H:%M:%S')
        crew_dict['shift_end'] = crew_dict['shift_end'].strftime('%H:%M:%S')
        crews_data.append(crew_dict)

    crews_df = pd.DataFrame(crews_data)

    # Save crew data
    crews_path = data_dir / "crews.parquet"
    crews_df.to_parquet(crews_path, index=False)
    print(f"  ✓ Crew data saved: {crews_path}")
    print(f"    - Total crews: {len(crews_df)}")
    print(f"    - Shifts: {crews_df['shift_start'].value_counts().to_dict()}")

    print("\n" + "=" * 60)
    print("✓ Data generation complete!")
    print("=" * 60)
    print(f"\nGenerated files in {data_dir}:")
    print(f"  - road_network.graphml")
    print(f"  - service_requests.parquet")
    print(f"  - crews.parquet")
    print()


if __name__ == "__main__":
    main()
