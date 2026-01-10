"""Simulation environment for tracking state and managing events."""

from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np

from ..data.schemas import ServiceRequest, Crew
from ..utils.distance import get_travel_time


@dataclass
class CrewState:
    """Track dynamic state of a crew during simulation."""
    crew: Crew
    current_location: Tuple[float, float]
    available_at: datetime
    assigned_requests: List[ServiceRequest] = field(default_factory=list)
    completed_requests: List[str] = field(default_factory=list)
    total_travel_time: float = 0.0
    total_service_time: float = 0.0

    def is_available(self, current_time: datetime) -> bool:
        """Check if crew is available at given time."""
        return current_time >= self.available_at


@dataclass
class RequestState:
    """Track dynamic state of a service request."""
    request: ServiceRequest
    assigned_crew_id: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    wait_time_minutes: Optional[float] = None

    @property
    def is_pending(self) -> bool:
        return self.assigned_crew_id is None

    @property
    def is_in_progress(self) -> bool:
        return self.started_at is not None and self.completed_at is None

    @property
    def is_completed(self) -> bool:
        return self.completed_at is not None


class SimulationEnvironment:
    """
    Manages the state of the simulation.

    Tracks:
    - Crew locations and availability
    - Request statuses (pending, in-progress, completed)
    - Time progression
    - Performance metrics accumulation
    """

    def __init__(
        self,
        crews: List[Crew],
        start_time: datetime,
        road_network=None
    ):
        """
        Initialize simulation environment.

        Args:
            crews: List of available crews
            start_time: Simulation start time
            road_network: Optional road network for travel time calculation
        """
        self.start_time = start_time
        self.current_time = start_time
        self.road_network = road_network

        # Initialize crew states
        self.crew_states = {
            crew.crew_id: CrewState(
                crew=crew,
                current_location=crew.current_location,
                available_at=start_time
            )
            for crew in crews
        }

        # Track all requests
        self.request_states: Dict[str, RequestState] = {}

        # Event log
        self.events = []

    def add_requests(self, requests: List[ServiceRequest]):
        """Add new service requests to the environment."""
        for request in requests:
            if request.request_id not in self.request_states:
                self.request_states[request.request_id] = RequestState(request=request)

    def get_pending_requests(self) -> List[ServiceRequest]:
        """Get all pending (unassigned) requests."""
        return [
            state.request
            for state in self.request_states.values()
            if state.is_pending
        ]

    def get_available_crews(self) -> List[Crew]:
        """Get all crews currently available."""
        return [
            state.crew
            for state in self.crew_states.values()
            if state.is_available(self.current_time)
        ]

    def assign_request(
        self,
        request_id: str,
        crew_id: str,
        predicted_duration: Optional[float] = None
    ):
        """
        Assign a request to a crew.

        Args:
            request_id: ID of request to assign
            crew_id: ID of crew to assign to
            predicted_duration: Predicted service duration in minutes
        """
        if request_id not in self.request_states:
            raise ValueError(f"Unknown request: {request_id}")

        if crew_id not in self.crew_states:
            raise ValueError(f"Unknown crew: {crew_id}")

        request_state = self.request_states[request_id]
        crew_state = self.crew_states[crew_id]

        # Assign the request
        request_state.assigned_crew_id = crew_id
        crew_state.assigned_requests.append(request_state.request)

        # Calculate travel time to request location
        travel_time = get_travel_time(
            crew_state.current_location,
            (request_state.request.latitude, request_state.request.longitude),
            self.road_network,
            rush_hour=self._is_rush_hour(self.current_time)
        )

        # Estimate service time
        if predicted_duration:
            service_time = predicted_duration
        elif request_state.request.estimated_duration:
            service_time = request_state.request.estimated_duration
        else:
            service_time = 45.0  # Default

        # Update crew availability
        arrival_time = self.current_time + timedelta(minutes=travel_time)
        completion_time = arrival_time + timedelta(minutes=service_time)

        crew_state.available_at = completion_time
        crew_state.total_travel_time += travel_time
        crew_state.total_service_time += service_time

        # Schedule completion event
        self.events.append({
            'type': 'request_started',
            'time': arrival_time,
            'request_id': request_id,
            'crew_id': crew_id
        })

        self.events.append({
            'type': 'request_completed',
            'time': completion_time,
            'request_id': request_id,
            'crew_id': crew_id,
            'travel_time': travel_time,
            'service_time': service_time
        })

    def step(self, time_delta_minutes: int = 1):
        """
        Advance simulation by time_delta_minutes.

        Processes all events that occur during this time step.

        Args:
            time_delta_minutes: Minutes to advance
        """
        next_time = self.current_time + timedelta(minutes=time_delta_minutes)

        # Process all events in this time window
        events_to_process = [
            event for event in self.events
            if self.current_time <= event['time'] < next_time
        ]

        for event in sorted(events_to_process, key=lambda e: e['time']):
            self._process_event(event)

        # Remove processed events
        self.events = [
            event for event in self.events
            if event['time'] >= next_time
        ]

        self.current_time = next_time

    def _process_event(self, event: dict):
        """Process a single event."""
        if event['type'] == 'request_started':
            request_state = self.request_states[event['request_id']]
            request_state.started_at = event['time']

            # Calculate wait time
            wait_time = (event['time'] - request_state.request.time_reported).total_seconds() / 60
            request_state.wait_time_minutes = wait_time

        elif event['type'] == 'request_completed':
            request_state = self.request_states[event['request_id']]
            crew_state = self.crew_states[event['crew_id']]

            request_state.completed_at = event['time']
            crew_state.completed_requests.append(event['request_id'])

            # Update crew location to request location
            crew_state.current_location = (
                request_state.request.latitude,
                request_state.request.longitude
            )

    def get_metrics(self) -> dict:
        """
        Calculate current simulation metrics.

        Returns:
            Dictionary of performance metrics
        """
        completed = [s for s in self.request_states.values() if s.is_completed]

        if not completed:
            return {
                'total_completed': 0,
                'avg_wait_time': 0.0,
                'avg_completion_time': 0.0,
                'total_travel_distance': 0.0
            }

        wait_times = [s.wait_time_minutes for s in completed if s.wait_time_minutes is not None]
        completion_times = [
            (s.completed_at - s.request.time_reported).total_seconds() / 60
            for s in completed
        ]

        total_travel = sum(crew.total_travel_time for crew in self.crew_states.values())
        total_service = sum(crew.total_service_time for crew in self.crew_states.values())

        return {
            'total_completed': len(completed),
            'total_pending': len([s for s in self.request_states.values() if s.is_pending]),
            'total_in_progress': len([s for s in self.request_states.values() if s.is_in_progress]),
            'avg_wait_time': np.mean(wait_times) if wait_times else 0.0,
            'median_wait_time': np.median(wait_times) if wait_times else 0.0,
            'avg_completion_time': np.mean(completion_times) if completion_times else 0.0,
            'median_completion_time': np.median(completion_times) if completion_times else 0.0,
            'total_travel_time': total_travel,
            'total_service_time': total_service,
            'crew_utilization': total_service / (total_service + total_travel) if total_service > 0 else 0.0
        }

    def _is_rush_hour(self, dt: datetime) -> bool:
        """Check if datetime is during rush hour."""
        hour = dt.hour
        return (7 <= hour <= 9) or (16 <= hour <= 18)
