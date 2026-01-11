"""Distance and travel time utilities."""

import numpy as np
import networkx as nx
from typing import Tuple, Optional
import ast


def haversine_distance(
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


def get_travel_time(
    origin: Tuple[float, float],
    destination: Tuple[float, float],
    road_network: Optional[nx.Graph] = None,
    rush_hour: bool = False
) -> float:
    """
    Calculate travel time between two points.

    Args:
        origin: (lat, lon) origin point
        destination: (lat, lon) destination point
        road_network: Optional road network graph
        rush_hour: Whether to apply rush hour multiplier

    Returns:
        Travel time in minutes
    """
    if road_network is not None:
        # Use road network if available
        try:
            # Find nearest nodes
            origin_node = _find_nearest_node(road_network, origin)
            dest_node = _find_nearest_node(road_network, destination)

            # Calculate shortest path
            path_length = nx.shortest_path_length(
                road_network,
                origin_node,
                dest_node,
                weight='weight'
            )

            # Apply rush hour multiplier
            if rush_hour:
                path_length *= 1.5

            return path_length

        except (nx.NetworkXNoPath, nx.NodeNotFound):
            # Fall back to straight-line distance
            pass

    # Fallback: straight-line distance with average speed
    dist_km = haversine_distance(origin, destination)
    avg_speed_kmh = 30 if not rush_hour else 20  # Slower in rush hour

    return (dist_km / avg_speed_kmh) * 60  # Convert to minutes


def _find_nearest_node(
    graph: nx.Graph,
    point: Tuple[float, float]
) -> Tuple[float, float]:
    """
    Find nearest node in graph to given point.

    Args:
        graph: Road network graph
        point: (lat, lon) point

    Returns:
        Nearest node coordinates
    """
    min_dist = float('inf')
    nearest_node = None

    for node in graph.nodes():
        # Handle node as either tuple or string
        if isinstance(node, str):
            # Parse string representation like "(lat, lon)" using ast.literal_eval
            node_coords = ast.literal_eval(node)
        else:
            node_coords = node

        dist = haversine_distance(point, node_coords)
        if dist < min_dist:
            min_dist = dist
            nearest_node = node_coords

    return nearest_node
