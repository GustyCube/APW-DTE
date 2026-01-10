"""Baseline dispatchers for comparison against AI optimizer."""

from datetime import datetime
from typing import List, Dict, Optional
from abc import ABC, abstractmethod

from ..data.schemas import ServiceRequest, Crew, Skill
from ..utils.distance import get_travel_time


class BaseDispatcher(ABC):
    """Abstract base class for dispatchers."""

    def __init__(self, road_network=None):
        """
        Initialize dispatcher.

        Args:
            road_network: Optional road network for travel time calculation
        """
        self.road_network = road_network

    @abstractmethod
    def optimize(
        self,
        requests: List[ServiceRequest],
        crews: List[Crew],
        current_time: datetime,
        predicted_durations: Optional[Dict[str, float]] = None
    ) -> Dict[str, List[ServiceRequest]]:
        """
        Assign requests to crews.

        Args:
            requests: List of pending service requests
            crews: List of available crews
            current_time: Current simulation time
            predicted_durations: Optional dict of request_id -> predicted duration

        Returns:
            Dict mapping crew_id to list of assigned requests (in order)
        """
        pass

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

    def _can_service(self, crew: Crew, request: ServiceRequest) -> bool:
        """Check if crew has required skills for request."""
        required_skills = self._get_required_skills(request.category)
        return required_skills.issubset(crew.skills)


class FIFODispatcher(BaseDispatcher):
    """
    First-In-First-Out dispatcher.

    Assigns requests in order of arrival time.
    Simple round-robin assignment to crews with skill matching.
    """

    def optimize(
        self,
        requests: List[ServiceRequest],
        crews: List[Crew],
        current_time: datetime,
        predicted_durations: Optional[Dict[str, float]] = None
    ) -> Dict[str, List[ServiceRequest]]:
        """Assign requests in FIFO order."""
        if not requests or not crews:
            return {crew.crew_id: [] for crew in crews}

        assignments = {crew.crew_id: [] for crew in crews}

        # Sort requests by time reported (oldest first)
        sorted_requests = sorted(requests, key=lambda r: r.time_reported)

        # Round-robin assignment with skill matching
        crew_idx = 0
        for request in sorted_requests:
            # Find next crew with required skills
            attempts = 0
            while attempts < len(crews):
                crew = crews[crew_idx % len(crews)]

                if self._can_service(crew, request):
                    assignments[crew.crew_id].append(request)
                    crew_idx += 1
                    break

                crew_idx += 1
                attempts += 1

        return assignments


class PriorityDispatcher(BaseDispatcher):
    """
    Rule-based priority dispatcher.

    Assigns based on simple priority rules:
    1. High historical escalation rate (> 0.7)
    2. Safety-critical categories (traffic_signal, streetlight)
    3. Older requests
    """

    def optimize(
        self,
        requests: List[ServiceRequest],
        crews: List[Crew],
        current_time: datetime,
        predicted_durations: Optional[Dict[str, float]] = None
    ) -> Dict[str, List[ServiceRequest]]:
        """Assign requests based on priority rules."""
        if not requests or not crews:
            return {crew.crew_id: [] for crew in crews}

        assignments = {crew.crew_id: [] for crew in crews}

        # Calculate priority scores
        def calculate_priority(request: ServiceRequest) -> float:
            score = 0.0

            # High escalation rate
            if request.historical_escalation_rate > 0.7:
                score += 100

            # Safety-critical categories
            if request.category in ['traffic_signal', 'streetlight']:
                score += 50

            # Age (hours since reported)
            age_hours = (current_time - request.time_reported).total_seconds() / 3600
            score += age_hours

            return score

        # Sort by priority (highest first)
        sorted_requests = sorted(requests, key=calculate_priority, reverse=True)

        # Assign to crews with skill matching
        crew_idx = 0
        for request in sorted_requests:
            attempts = 0
            while attempts < len(crews):
                crew = crews[crew_idx % len(crews)]

                if self._can_service(crew, request):
                    assignments[crew.crew_id].append(request)
                    crew_idx += 1
                    break

                crew_idx += 1
                attempts += 1

        return assignments


class NearestDispatcher(BaseDispatcher):
    """
    Greedy nearest-neighbor dispatcher.

    Assigns each crew to its nearest pending request.
    """

    def optimize(
        self,
        requests: List[ServiceRequest],
        crews: List[Crew],
        current_time: datetime,
        predicted_durations: Optional[Dict[str, float]] = None
    ) -> Dict[str, List[ServiceRequest]]:
        """Assign crews to nearest requests."""
        if not requests or not crews:
            return {crew.crew_id: [] for crew in crews}

        assignments = {crew.crew_id: [] for crew in crews}
        remaining_requests = list(requests)

        # Assign one request per crew (greedy nearest)
        for crew in crews:
            if not remaining_requests:
                break

            # Find nearest request with skill match
            best_request = None
            best_distance = float('inf')

            for request in remaining_requests:
                if self._can_service(crew, request):
                    travel_time = get_travel_time(
                        crew.current_location,
                        (request.latitude, request.longitude),
                        self.road_network
                    )

                    if travel_time < best_distance:
                        best_distance = travel_time
                        best_request = request

            if best_request:
                assignments[crew.crew_id].append(best_request)
                remaining_requests.remove(best_request)

        return assignments
