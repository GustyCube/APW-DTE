"""Generate synthetic road network for the city."""

import networkx as nx
import numpy as np
from typing import Tuple


class RoadNetworkGenerator:
    """Generates a realistic city road network."""

    def __init__(
        self,
        city_size_km: float = 10.0,
        grid_spacing_km: float = 0.5,
        seed: int = 42
    ):
        """
        Initialize road network generator.

        Args:
            city_size_km: Size of city in kilometers (square)
            grid_spacing_km: Spacing between grid roads
            seed: Random seed for reproducibility
        """
        self.city_size_km = city_size_km
        self.grid_spacing_km = grid_spacing_km
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def generate(self) -> nx.Graph:
        """
        Generate road network as a NetworkX graph.

        Returns:
            NetworkX graph with nodes (lat, lon) and edge weights (travel time)
        """
        # Create base grid
        num_nodes_per_side = int(self.city_size_km / self.grid_spacing_km) + 1
        graph = nx.grid_2d_graph(num_nodes_per_side, num_nodes_per_side)

        # Convert grid coordinates to lat/lon
        # Assume city center at (40.0, -75.0) for example
        center_lat = 40.0
        center_lon = -75.0

        # 1 degree lat ≈ 111 km, 1 degree lon ≈ 85 km at this latitude
        km_per_deg_lat = 111.0
        km_per_deg_lon = 85.0

        # Relabel nodes with actual lat/lon coordinates
        pos_mapping = {}
        for i, j in graph.nodes():
            # Convert grid position to km from center
            km_from_center_lat = (i - num_nodes_per_side / 2) * self.grid_spacing_km
            km_from_center_lon = (j - num_nodes_per_side / 2) * self.grid_spacing_km

            # Convert to lat/lon
            lat = center_lat + km_from_center_lat / km_per_deg_lat
            lon = center_lon + km_from_center_lon / km_per_deg_lon

            pos_mapping[(i, j)] = (round(lat, 6), round(lon, 6))

        graph = nx.relabel_nodes(graph, pos_mapping)

        # Add some diagonal roads (arterial roads)
        nodes = list(graph.nodes())
        num_arterials = min(10, len(nodes) // 20)

        for _ in range(num_arterials):
            start_idx = self.rng.integers(0, len(nodes))
            end_idx = self.rng.integers(0, len(nodes))
            start_node = nodes[start_idx]
            end_node = nodes[end_idx]

            # Add arterial road if distance is reasonable
            dist = self._haversine_distance(start_node, end_node)
            if 1.0 < dist < 5.0:  # Between 1 and 5 km
                graph.add_edge(start_node, end_node)

        # Assign edge weights (travel time in minutes)
        for u, v in graph.edges():
            dist_km = self._haversine_distance(u, v)

            # Determine road type based on edge
            # Grid edges are local roads (40 km/h avg)
            # Diagonal edges are arterial roads (60 km/h avg)
            u_lat, u_lon = u
            v_lat, v_lon = v

            # Check if it's a grid edge (aligned on lat or lon)
            is_grid_edge = (abs(u_lat - v_lat) < 0.0001) or (abs(u_lon - v_lon) < 0.0001)

            if is_grid_edge:
                # Local road
                speed_kmh = self.rng.normal(40, 5)
                speed_kmh = max(25, min(50, speed_kmh))  # Clamp to 25-50
            else:
                # Arterial road
                speed_kmh = self.rng.normal(60, 10)
                speed_kmh = max(45, min(75, speed_kmh))  # Clamp to 45-75

            # Travel time in minutes
            travel_time_min = (dist_km / speed_kmh) * 60

            # Add some variability for traffic
            travel_time_min *= self.rng.uniform(0.9, 1.1)

            graph[u][v]['weight'] = travel_time_min
            graph[u][v]['distance_km'] = dist_km
            graph[u][v]['speed_kmh'] = speed_kmh

        return graph

    def _haversine_distance(
        self,
        point1: Tuple[float, float],
        point2: Tuple[float, float]
    ) -> float:
        """
        Calculate distance between two points using Haversine formula.

        Args:
            point1: (lat, lon) tuple
            point2: (lat, lon) tuple

        Returns:
            Distance in kilometers
        """
        lat1, lon1 = point1
        lat2, lon2 = point2

        # Convert to radians
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(a))

        # Earth radius in km
        r = 6371

        return c * r

    def get_nearest_node(
        self,
        graph: nx.Graph,
        lat: float,
        lon: float
    ) -> Tuple[float, float]:
        """
        Find nearest node in graph to given coordinates.

        Args:
            graph: Road network graph
            lat: Latitude
            lon: Longitude

        Returns:
            Nearest node (lat, lon)
        """
        min_dist = float('inf')
        nearest_node = None

        for node in graph.nodes():
            dist = self._haversine_distance((lat, lon), node)
            if dist < min_dist:
                min_dist = dist
                nearest_node = node

        return nearest_node
