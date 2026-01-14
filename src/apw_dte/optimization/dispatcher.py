"""Dispatch optimizer using OR-Tools VRP solver."""

import numpy as np
import networkx as nx
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

from ..data.schemas import ServiceRequest, Crew, Skill
from ..utils.distance import get_travel_time, haversine_distance


class ORToolsDispatcher:
    """
    Vehicle Routing Problem solver using Google OR-Tools.

    Optimizes crew dispatch considering:
    - Priority-weighted completion time
    - Skill matching constraints
    - Shift time windows
    - Travel distances
    - Workload fairness
    """

    def __init__(
        self,
        road_network: Optional[nx.Graph] = None,
        priority_weight: float = 10.0,
        search_time_limit: int = 30,
        max_requests_per_optimization: int = 100
    ):
        """
        Initialize OR-Tools dispatcher.

        Args:
            road_network: Road network for travel time calculation
            priority_weight: Weight for priority in objective
            search_time_limit: Time limit for solver in seconds
            max_requests_per_optimization: Max requests to consider per optimization call
        """
        self.road_network = road_network
        self.priority_weight = priority_weight
        self.search_time_limit = search_time_limit
        self.max_requests_per_optimization = max_requests_per_optimization

    def optimize(
        self,
        requests: List[ServiceRequest],
        crews: List[Crew],
        current_time: datetime,
        predicted_durations: Optional[Dict[str, float]] = None
    ) -> Dict[str, List[ServiceRequest]]:
        """
        Solve VRP to assign requests to crews.

        Args:
            requests: List of pending service requests
            crews: List of available crews
            current_time: Current simulation time
            predicted_durations: Dict of request_id -> predicted duration

        Returns:
            Dict mapping crew_id to list of assigned requests (in order)
        """
        if not requests or not crews:
            return {crew.crew_id: [] for crew in crews}

        # Limit number of requests to avoid exponential complexity
        # Prioritize by escalation rate and age
        if len(requests) > self.max_requests_per_optimization:
            sorted_requests = sorted(
                requests,
                key=lambda r: (-r.historical_escalation_rate, r.time_reported)
            )
            requests = sorted_requests[:self.max_requests_per_optimization]

        # Build distance/time matrix
        locations, request_map = self._build_location_list(requests, crews)
        time_matrix = self._build_time_matrix(locations, current_time)

        # Create routing model
        # For multi-vehicle VRP, each vehicle starts at its own depot
        depot_indices = [i for i in range(len(crews))]
        manager = pywrapcp.RoutingIndexManager(
            len(locations),
            len(crews),
            depot_indices,  # Start locations
            depot_indices   # End locations (return to same depot)
        )
        routing = pywrapcp.RoutingModel(manager)

        # Register transit callback (travel time between locations)
        def time_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return int(time_matrix[from_node][to_node])

        transit_callback_index = routing.RegisterTransitCallback(time_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

        # Add time dimension (shift constraints)
        shift_duration_minutes = 8 * 60  # 8-hour shifts
        routing.AddDimension(
            transit_callback_index,
            30,  # Max waiting time (slack_max)
            shift_duration_minutes,  # Max capacity
            True,  # fix_start_cumul_to_zero
            'Time'  # dimension_name
        )
        time_dimension = routing.GetDimensionOrDie('Time')

        # Add service time at each location
        for request_idx, request in enumerate(requests):
            index = manager.NodeToIndex(len(crews) + request_idx)

            # Get predicted duration
            if predicted_durations and request.request_id in predicted_durations:
                service_time = int(predicted_durations[request.request_id])
            else:
                service_time = int(request.estimated_duration or 45.0)

            time_dimension.CumulVar(index).SetRange(0, shift_duration_minutes)
            routing.AddConstantDimensionWithSlack(
                0,  # No transit
                service_time,  # Service time
                shift_duration_minutes,
                True,
                f'Service_{request_idx}'
            )

        # Add skill matching constraints
        self._add_skill_constraints(routing, manager, requests, crews)

        # Add priority penalties for high-priority requests
        self._add_priority_penalties(routing, manager, requests, crews)

        # Set search parameters
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        search_parameters.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        search_parameters.time_limit.seconds = self.search_time_limit
        search_parameters.log_search = False

        # Solve
        solution = routing.SolveWithParameters(search_parameters)

        if solution:
            return self._extract_solution(
                manager,
                routing,
                solution,
                requests,
                crews,
                request_map
            )
        else:
            # Fallback to simple greedy assignment
            return self._greedy_fallback(requests, crews, current_time, predicted_durations)

    def _build_location_list(
        self,
        requests: List[ServiceRequest],
        crews: List[Crew]
    ) -> tuple:
        """
        Build list of all locations (crew depots + request locations).

        Returns:
            Tuple of (locations list, request index map)
        """
        locations = []
        request_map = {}

        # Add crew starting locations (depots)
        for crew in crews:
            locations.append(crew.current_location)

        # Add request locations
        for idx, request in enumerate(requests):
            locations.append((request.latitude, request.longitude))
            request_map[len(crews) + idx] = request

        return locations, request_map

    def _build_time_matrix(
        self,
        locations: List[tuple],
        current_time: datetime
    ) -> List[List[int]]:
        """
        Build matrix of travel times between all locations.

        Returns:
            2D matrix of travel times in minutes (as integers)
        """
        n = len(locations)
        matrix = [[0] * n for _ in range(n)]

        is_rush_hour = self._is_rush_hour(current_time)

        for i in range(n):
            for j in range(n):
                if i != j:
                    travel_time = get_travel_time(
                        locations[i],
                        locations[j],
                        self.road_network,
                        rush_hour=is_rush_hour
                    )
                    matrix[i][j] = int(travel_time)

        return matrix

    def _add_skill_constraints(
        self,
        routing,
        manager,
        requests: List[ServiceRequest],
        crews: List[Crew]
    ):
        """Add skill matching constraints to routing model."""
        for request_idx, request in enumerate(requests):
            required_skills = self._get_required_skills(request.category)

            # Get node index for this request
            node_index = len(crews) + request_idx
            index = manager.NodeToIndex(node_index)

            # Find which crews can service this request
            allowed_vehicles = []
            for crew_idx, crew in enumerate(crews):
                if required_skills.issubset(crew.skills):
                    allowed_vehicles.append(crew_idx)

            # If no crew can service it, allow all crews (fallback)
            if not allowed_vehicles:
                allowed_vehicles = list(range(len(crews)))

            # Set allowed vehicles for this node - needs to be a list of ints
            routing.VehicleVar(index).SetValues(allowed_vehicles)

    def _add_priority_penalties(
        self,
        routing,
        manager,
        requests: List[ServiceRequest],
        crews: List[Crew]
    ):
        """Add penalty costs for not serving high-priority requests early."""
        for request_idx, request in enumerate(requests):
            priority = request.priority_score if request.priority_score else request.historical_escalation_rate

            # High priority requests have high penalty if not served
            if priority > 0.7:
                node_index = len(crews) + request_idx
                index = manager.NodeToIndex(node_index)

                # Penalty for dropping this request (make it very high for urgent requests)
                penalty = int(self.priority_weight * priority * 10000)
                routing.AddDisjunction([index], penalty)

    def _extract_solution(
        self,
        manager,
        routing,
        solution,
        requests: List[ServiceRequest],
        crews: List[Crew],
        request_map: Dict
    ) -> Dict[str, List[ServiceRequest]]:
        """Extract solution from OR-Tools solver."""
        assignments = {crew.crew_id: [] for crew in crews}

        for crew_idx, crew in enumerate(crews):
            index = routing.Start(crew_idx)
            route = []

            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)

                # Check if this is a request (not a depot)
                if node_index in request_map:
                    route.append(request_map[node_index])

                index = solution.Value(routing.NextVar(index))

            assignments[crew.crew_id] = route

        return assignments

    def _get_required_skills(self, category: str) -> set:
        """Get required skills for a request category."""
        skill_mapping = {
            'pothole': {Skill.ASPHALT},
            'streetlight': {Skill.ELECTRICAL},
            'sign_damage': {Skill.SIGNAGE},
            'debris': {Skill.GENERAL_MAINTENANCE},
            'graffiti': {Skill.GENERAL_MAINTENANCE},
            'traffic_signal': {Skill.ELECTRICAL}
        }
        return skill_mapping.get(category, {Skill.GENERAL_MAINTENANCE})

    def _is_rush_hour(self, dt: datetime) -> bool:
        """Check if datetime is during rush hour."""
        hour = dt.hour
        return (7 <= hour <= 9) or (16 <= hour <= 18)

    def _greedy_fallback(
        self,
        requests: List[ServiceRequest],
        crews: List[Crew],
        current_time: datetime,
        predicted_durations: Optional[Dict[str, float]]
    ) -> Dict[str, List[ServiceRequest]]:
        """Simple greedy fallback if OR-Tools fails."""
        assignments = {crew.crew_id: [] for crew in crews}

        # Sort by priority
        sorted_requests = sorted(
            requests,
            key=lambda r: r.priority_score if r.priority_score else r.historical_escalation_rate,
            reverse=True
        )

        # Simple round-robin assignment
        for idx, request in enumerate(sorted_requests):
            crew_idx = idx % len(crews)
            crew = crews[crew_idx]

            # Check skill match
            required_skills = self._get_required_skills(request.category)
            if required_skills.issubset(crew.skills):
                assignments[crew.crew_id].append(request)

        return assignments
