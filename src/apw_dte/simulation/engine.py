"""Main simulation engine for dispatch system evaluation."""

from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pandas as pd
import numpy as np

from ..data.schemas import ServiceRequest, Crew
from .environment import SimulationEnvironment
from .metrics import calculate_metrics, DispatchMetrics


class SimulationEngine:
    """
    Main simulation engine for evaluating dispatch strategies.

    Runs time-stepped simulation with:
    - Rolling-horizon optimization (re-optimize every N minutes)
    - Dynamic request arrivals
    - Crew state tracking
    - Performance metrics collection
    """

    def __init__(
        self,
        dispatcher,
        crews: List[Crew],
        start_time: datetime,
        end_time: datetime,
        road_network=None,
        reoptimize_interval_minutes: int = 30,
        time_step_minutes: int = 1,
        ml_models: Optional[Dict] = None,
        verbose: bool = True,
        progress_callback=None
    ):
        """
        Initialize simulation engine.

        Args:
            dispatcher: Dispatcher instance (baseline or AI optimizer)
            crews: List of available crews
            start_time: Simulation start time
            end_time: Simulation end time
            road_network: Optional road network for travel calculations
            reoptimize_interval_minutes: How often to re-optimize assignments
            time_step_minutes: Time step for simulation advancement
            ml_models: Optional dict with 'priority_scorer' and 'duration_estimator'
            verbose: Whether to print progress updates
            progress_callback: Optional callback(msg) for progress updates
        """
        self.dispatcher = dispatcher
        self.crews = crews
        self.start_time = start_time
        self.end_time = end_time
        self.road_network = road_network
        self.reoptimize_interval_minutes = reoptimize_interval_minutes
        self.time_step_minutes = time_step_minutes
        self.ml_models = ml_models or {}
        self.verbose = verbose
        self.progress_callback = progress_callback

        self.environment = SimulationEnvironment(
            crews=crews,
            start_time=start_time,
            road_network=road_network
        )

        # Track all requests by arrival time
        self.all_requests = []
        self.next_reoptimize_time = start_time

    def load_requests(self, requests: List[ServiceRequest]):
        """
        Load service requests for the simulation.

        Args:
            requests: List of all service requests
        """
        self.all_requests = sorted(requests, key=lambda r: r.time_reported)

    def run(self) -> DispatchMetrics:
        """
        Run the full simulation.

        Returns:
            Final performance metrics
        """
        if self.verbose:
            print(f"Starting simulation: {self.start_time} to {self.end_time}")
            print(f"Total requests to simulate: {len(self.all_requests)}")
            print(f"Reoptimization interval: {self.reoptimize_interval_minutes} minutes")

        request_idx = 0

        while self.environment.current_time < self.end_time:
            # Add new requests that have arrived
            while (request_idx < len(self.all_requests) and
                   self.all_requests[request_idx].time_reported <= self.environment.current_time):
                new_request = self.all_requests[request_idx]

                # Add ML predictions if models available
                if self.ml_models:
                    new_request = self._add_ml_predictions(new_request)

                self.environment.add_requests([new_request])
                request_idx += 1

            # Re-optimize if it's time
            if self.environment.current_time >= self.next_reoptimize_time:
                self._reoptimize()
                self.next_reoptimize_time += timedelta(minutes=self.reoptimize_interval_minutes)

            # Advance simulation
            self.environment.step(self.time_step_minutes)

            # Progress reporting (every 30 minutes simulated time)
            if self.environment.current_time.minute in [0, 30] and self.environment.current_time.second == 0:
                metrics = self.environment.get_metrics()
                msg = (f"  [{self.environment.current_time.strftime('%Y-%m-%d %H:%M')}] "
                       f"Completed: {metrics['total_completed']}, "
                       f"Pending: {metrics['total_pending']}, "
                       f"In Progress: {metrics['total_in_progress']}")
                if self.verbose:
                    print(msg)
                if self.progress_callback:
                    self.progress_callback(msg)

        if self.verbose:
            print(f"\nSimulation complete!")
        final_metrics = calculate_metrics(self.environment)
        if self.verbose:
            print(f"Total completed: {final_metrics.completed_requests}/{final_metrics.total_requests}")

        return final_metrics

    def _add_ml_predictions(self, request: ServiceRequest) -> ServiceRequest:
        """Add ML model predictions to request."""
        # For now, just return the request as-is
        # The models will be used during optimization
        return request

    def _reoptimize(self):
        """Run optimization to assign pending requests to available crews."""
        pending_requests = self.environment.get_pending_requests()
        available_crews = self.environment.get_available_crews()

        if not pending_requests or not available_crews:
            return

        # Prepare predicted durations if duration model available
        predicted_durations = None
        if 'duration_estimator' in self.ml_models and 'feature_engineer' in self.ml_models:
            try:
                predicted_durations = self._predict_durations(pending_requests)
            except Exception as e:
                print(f"Warning: Duration prediction failed: {e}")

        # Run dispatcher optimization
        assignments = self.dispatcher.optimize(
            requests=pending_requests,
            crews=available_crews,
            current_time=self.environment.current_time,
            predicted_durations=predicted_durations
        )

        # Apply assignments to environment
        for crew_id, assigned_requests in assignments.items():
            for request in assigned_requests:
                duration = (
                    predicted_durations.get(request.request_id)
                    if predicted_durations
                    else request.estimated_duration
                )

                self.environment.assign_request(
                    request.request_id,
                    crew_id,
                    predicted_duration=duration
                )

    def _predict_durations(self, requests: List[ServiceRequest]) -> Dict[str, float]:
        """
        Predict service durations using ML model.

        Args:
            requests: List of service requests

        Returns:
            Dict mapping request_id to predicted duration (minutes)
        """
        if 'duration_estimator' not in self.ml_models or 'feature_engineer' not in self.ml_models:
            return {}

        # Convert requests to DataFrame
        request_data = []
        for req in requests:
            request_data.append({
                'request_id': req.request_id,
                'category': req.category,
                'latitude': req.latitude,
                'longitude': req.longitude,
                'time_reported': req.time_reported,
                'neighborhood': req.neighborhood,
                'historical_escalation_rate': req.historical_escalation_rate,
                'weather_conditions': req.weather_conditions,
                'priority_score': req.priority_score or 0.0
            })

        df = pd.DataFrame(request_data)

        # Feature engineering
        feature_eng = self.ml_models['feature_engineer']
        features = feature_eng.transform(df)
        feature_names = feature_eng.get_feature_names()

        # Ensure all required features exist
        for feature in feature_names:
            if feature not in features.columns:
                features[feature] = 0  # Fill missing features with 0

        # Predict
        duration_model = self.ml_models['duration_estimator']
        predictions = duration_model.predict(features[feature_names])

        # Return as dict
        return {
            req.request_id: max(10.0, pred)  # Ensure minimum duration
            for req, pred in zip(requests, predictions)
        }


def run_comparative_simulation(
    dispatcher_baseline,
    dispatcher_ai,
    requests: List[ServiceRequest],
    crews: List[Crew],
    start_time: datetime,
    end_time: datetime,
    road_network=None,
    ml_models: Optional[Dict] = None,
    verbose: bool = True
) -> Dict[str, DispatchMetrics]:
    """
    Run both baseline and AI dispatcher simulations for comparison.

    Args:
        dispatcher_baseline: Baseline dispatcher
        dispatcher_ai: AI optimizer dispatcher
        requests: List of service requests
        crews: List of crews
        start_time: Simulation start time
        end_time: Simulation end time
        road_network: Optional road network
        ml_models: Optional ML models dict
        verbose: Whether to print progress updates

    Returns:
        Dict with 'baseline' and 'ai' metrics
    """
    if verbose:
        print("\n" + "=" * 80)
        print("BASELINE DISPATCHER")
        print("=" * 80)

    baseline_engine = SimulationEngine(
        dispatcher=dispatcher_baseline,
        crews=crews,
        start_time=start_time,
        end_time=end_time,
        road_network=road_network,
        ml_models=None,  # Baseline doesn't use ML
        verbose=verbose
    )
    baseline_engine.load_requests(requests)
    baseline_metrics = baseline_engine.run()

    if verbose:
        print("\n" + "=" * 80)
        print("AI OPTIMIZER")
        print("=" * 80)

    ai_engine = SimulationEngine(
        dispatcher=dispatcher_ai,
        crews=crews,
        start_time=start_time,
        end_time=end_time,
        road_network=road_network,
        ml_models=ml_models,
        verbose=verbose
    )
    ai_engine.load_requests(requests)
    ai_metrics = ai_engine.run()

    return {
        'baseline': baseline_metrics,
        'ai': ai_metrics
    }
