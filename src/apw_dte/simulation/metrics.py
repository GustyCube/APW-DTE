"""Performance metrics calculation and statistical analysis."""

import numpy as np
import pandas as pd
from typing import Dict, List
from scipy import stats
from dataclasses import dataclass


@dataclass
class DispatchMetrics:
    """Container for dispatch performance metrics."""

    # Completion metrics
    total_requests: int
    completed_requests: int
    completion_rate: float

    # Time metrics
    avg_wait_time: float
    median_wait_time: float
    p95_wait_time: float
    avg_completion_time: float
    median_completion_time: float

    # Efficiency metrics
    total_travel_time: float
    total_service_time: float
    avg_travel_per_request: float
    crew_utilization: float

    # Fairness metrics
    neighborhood_disparity: float  # Std dev of avg wait times by neighborhood
    priority_adherence: float  # % of high-priority requests completed quickly

    # Distribution data (for analysis)
    wait_times: List[float]
    completion_times: List[float]
    neighborhoods: List[str]

    def to_dict(self) -> dict:
        """Convert to dictionary for easier comparison."""
        return {
            'total_requests': self.total_requests,
            'completed_requests': self.completed_requests,
            'completion_rate': self.completion_rate,
            'avg_wait_time': self.avg_wait_time,
            'median_wait_time': self.median_wait_time,
            'p95_wait_time': self.p95_wait_time,
            'avg_completion_time': self.avg_completion_time,
            'median_completion_time': self.median_completion_time,
            'total_travel_time': self.total_travel_time,
            'total_service_time': self.total_service_time,
            'avg_travel_per_request': self.avg_travel_per_request,
            'crew_utilization': self.crew_utilization,
            'neighborhood_disparity': self.neighborhood_disparity,
            'priority_adherence': self.priority_adherence
        }


def calculate_metrics(environment) -> DispatchMetrics:
    """
    Calculate comprehensive performance metrics from simulation environment.

    Args:
        environment: SimulationEnvironment instance

    Returns:
        DispatchMetrics object
    """
    # Get completed requests
    completed_states = [
        state for state in environment.request_states.values()
        if state.is_completed
    ]

    total_requests = len(environment.request_states)
    completed_requests = len(completed_states)
    completion_rate = completed_requests / total_requests if total_requests > 0 else 0.0

    if not completed_states:
        # Return empty metrics if nothing completed
        return DispatchMetrics(
            total_requests=total_requests,
            completed_requests=0,
            completion_rate=0.0,
            avg_wait_time=0.0,
            median_wait_time=0.0,
            p95_wait_time=0.0,
            avg_completion_time=0.0,
            median_completion_time=0.0,
            total_travel_time=0.0,
            total_service_time=0.0,
            avg_travel_per_request=0.0,
            crew_utilization=0.0,
            neighborhood_disparity=0.0,
            priority_adherence=0.0,
            wait_times=[],
            completion_times=[],
            neighborhoods=[]
        )

    # Extract metrics
    wait_times = [s.wait_time_minutes for s in completed_states if s.wait_time_minutes is not None]
    completion_times = [
        (s.completed_at - s.request.time_reported).total_seconds() / 60
        for s in completed_states
        if s.completed_at is not None
    ]
    neighborhoods = [s.request.neighborhood for s in completed_states]

    # Time metrics
    avg_wait_time = np.mean(wait_times) if wait_times else 0.0
    median_wait_time = np.median(wait_times) if wait_times else 0.0
    p95_wait_time = np.percentile(wait_times, 95) if wait_times else 0.0
    avg_completion_time = np.mean(completion_times) if completion_times else 0.0
    median_completion_time = np.median(completion_times) if completion_times else 0.0

    # Travel metrics
    total_travel_time = sum(crew.total_travel_time for crew in environment.crew_states.values())
    total_service_time = sum(crew.total_service_time for crew in environment.crew_states.values())
    avg_travel_per_request = total_travel_time / completed_requests if completed_requests > 0 else 0.0

    # Crew utilization
    total_time = total_travel_time + total_service_time
    crew_utilization = total_service_time / total_time if total_time > 0 else 0.0

    # Fairness: neighborhood disparity
    neighborhood_wait_times = {}
    for state in completed_states:
        if state.wait_time_minutes is not None:
            neighborhood = state.request.neighborhood
            if neighborhood not in neighborhood_wait_times:
                neighborhood_wait_times[neighborhood] = []
            neighborhood_wait_times[neighborhood].append(state.wait_time_minutes)

    avg_wait_by_neighborhood = [
        np.mean(times) for times in neighborhood_wait_times.values()
        if times
    ]
    neighborhood_disparity = np.std(avg_wait_by_neighborhood) if len(avg_wait_by_neighborhood) > 1 else 0.0

    # Priority adherence: % of high-priority requests completed within 2 hours
    high_priority_states = [
        s for s in completed_states
        if (s.request.priority_score and s.request.priority_score > 0.7) or
           (s.request.historical_escalation_rate > 0.7)
    ]

    if high_priority_states:
        completed_quickly = sum(
            1 for s in high_priority_states
            if s.wait_time_minutes is not None and s.wait_time_minutes <= 120
        )
        priority_adherence = completed_quickly / len(high_priority_states)
    else:
        priority_adherence = 0.0

    return DispatchMetrics(
        total_requests=total_requests,
        completed_requests=completed_requests,
        completion_rate=completion_rate,
        avg_wait_time=avg_wait_time,
        median_wait_time=median_wait_time,
        p95_wait_time=p95_wait_time,
        avg_completion_time=avg_completion_time,
        median_completion_time=median_completion_time,
        total_travel_time=total_travel_time,
        total_service_time=total_service_time,
        avg_travel_per_request=avg_travel_per_request,
        crew_utilization=crew_utilization,
        neighborhood_disparity=neighborhood_disparity,
        priority_adherence=priority_adherence,
        wait_times=wait_times,
        completion_times=completion_times,
        neighborhoods=neighborhoods
    )


def compare_dispatchers(
    baseline_metrics: DispatchMetrics,
    ai_metrics: DispatchMetrics
) -> Dict[str, dict]:
    """
    Compare two dispatchers using statistical tests.

    Args:
        baseline_metrics: Metrics from baseline dispatcher
        ai_metrics: Metrics from AI optimizer

    Returns:
        Dictionary with comparison results and statistical significance
    """
    results = {}

    # Wait time comparison
    if baseline_metrics.wait_times and ai_metrics.wait_times:
        t_stat, p_value = stats.ttest_ind(
            baseline_metrics.wait_times,
            ai_metrics.wait_times,
            equal_var=False
        )

        pct_improvement = (
            (baseline_metrics.avg_wait_time - ai_metrics.avg_wait_time) /
            baseline_metrics.avg_wait_time * 100
        ) if baseline_metrics.avg_wait_time > 0 else 0.0

        results['wait_time'] = {
            'baseline_avg': baseline_metrics.avg_wait_time,
            'ai_avg': ai_metrics.avg_wait_time,
            'improvement_pct': pct_improvement,
            't_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'better': ai_metrics.avg_wait_time < baseline_metrics.avg_wait_time
        }

    # Completion rate comparison
    results['completion_rate'] = {
        'baseline': baseline_metrics.completion_rate,
        'ai': ai_metrics.completion_rate,
        'improvement': ai_metrics.completion_rate - baseline_metrics.completion_rate,
        'better': ai_metrics.completion_rate > baseline_metrics.completion_rate
    }

    # Travel efficiency comparison
    results['travel_efficiency'] = {
        'baseline_avg_travel': baseline_metrics.avg_travel_per_request,
        'ai_avg_travel': ai_metrics.avg_travel_per_request,
        'improvement_pct': (
            (baseline_metrics.avg_travel_per_request - ai_metrics.avg_travel_per_request) /
            baseline_metrics.avg_travel_per_request * 100
        ) if baseline_metrics.avg_travel_per_request > 0 else 0.0,
        'better': ai_metrics.avg_travel_per_request < baseline_metrics.avg_travel_per_request
    }

    # Fairness comparison
    results['fairness'] = {
        'baseline_disparity': baseline_metrics.neighborhood_disparity,
        'ai_disparity': ai_metrics.neighborhood_disparity,
        'improvement_pct': (
            (baseline_metrics.neighborhood_disparity - ai_metrics.neighborhood_disparity) /
            baseline_metrics.neighborhood_disparity * 100
        ) if baseline_metrics.neighborhood_disparity > 0 else 0.0,
        'better': ai_metrics.neighborhood_disparity < baseline_metrics.neighborhood_disparity
    }

    # Priority adherence
    results['priority_adherence'] = {
        'baseline': baseline_metrics.priority_adherence,
        'ai': ai_metrics.priority_adherence,
        'improvement': ai_metrics.priority_adherence - baseline_metrics.priority_adherence,
        'better': ai_metrics.priority_adherence > baseline_metrics.priority_adherence
    }

    return results


def print_comparison_report(
    baseline_name: str,
    ai_name: str,
    baseline_metrics: DispatchMetrics,
    ai_metrics: DispatchMetrics
):
    """
    Print a formatted comparison report.

    Args:
        baseline_name: Name of baseline dispatcher
        ai_name: Name of AI dispatcher
        baseline_metrics: Baseline metrics
        ai_metrics: AI metrics
    """
    comparison = compare_dispatchers(baseline_metrics, ai_metrics)

    print("=" * 80)
    print(f"DISPATCH COMPARISON: {baseline_name} vs {ai_name}")
    print("=" * 80)

    print(f"\nCompletion Rate:")
    print(f"  {baseline_name}: {baseline_metrics.completion_rate:.2%}")
    print(f"  {ai_name}: {ai_metrics.completion_rate:.2%}")
    print(f"  Improvement: {comparison['completion_rate']['improvement']:.2%}")

    print(f"\nAverage Wait Time:")
    print(f"  {baseline_name}: {baseline_metrics.avg_wait_time:.1f} min")
    print(f"  {ai_name}: {ai_metrics.avg_wait_time:.1f} min")
    if 'wait_time' in comparison:
        print(f"  Improvement: {comparison['wait_time']['improvement_pct']:.1f}%")
        print(f"  Statistical significance: p = {comparison['wait_time']['p_value']:.4f}")
        if comparison['wait_time']['significant']:
            print(f"  ✓ SIGNIFICANT (p < 0.05)")

    print(f"\nMedian Wait Time:")
    print(f"  {baseline_name}: {baseline_metrics.median_wait_time:.1f} min")
    print(f"  {ai_name}: {ai_metrics.median_wait_time:.1f} min")

    print(f"\nTravel Efficiency:")
    print(f"  {baseline_name}: {baseline_metrics.avg_travel_per_request:.1f} min/request")
    print(f"  {ai_name}: {ai_metrics.avg_travel_per_request:.1f} min/request")
    print(f"  Improvement: {comparison['travel_efficiency']['improvement_pct']:.1f}%")

    print(f"\nNeighborhood Fairness (lower is better):")
    print(f"  {baseline_name}: {baseline_metrics.neighborhood_disparity:.2f}")
    print(f"  {ai_name}: {ai_metrics.neighborhood_disparity:.2f}")
    print(f"  Improvement: {comparison['fairness']['improvement_pct']:.1f}%")

    print(f"\nPriority Adherence:")
    print(f"  {baseline_name}: {baseline_metrics.priority_adherence:.2%}")
    print(f"  {ai_name}: {ai_metrics.priority_adherence:.2%}")
    print(f"  Improvement: {comparison['priority_adherence']['improvement']:.2%}")

    print(f"\nCrew Utilization:")
    print(f"  {baseline_name}: {baseline_metrics.crew_utilization:.2%}")
    print(f"  {ai_name}: {ai_metrics.crew_utilization:.2%}")

    print("\n" + "=" * 80)
