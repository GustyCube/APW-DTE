"""Streamlit dashboard for APW-DTE dispatch system."""

import streamlit as st
import pandas as pd
import networkx as nx
import joblib
from pathlib import Path
from datetime import datetime, time, timedelta
import sys
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from apw_dte.data.schemas import ServiceRequest, Crew, Skill
from apw_dte.simulation.engine import run_comparative_simulation
from apw_dte.simulation.baseline import FIFODispatcher, PriorityDispatcher, NearestDispatcher
from apw_dte.simulation.metrics import print_comparison_report, compare_dispatchers
from apw_dte.optimization.dispatcher import ORToolsDispatcher


@st.cache_data
def load_data():
    """Load all data files."""
    base_dir = Path(__file__).parent.parent.parent.parent
    data_dir = base_dir / "data" / "raw"
    models_dir = base_dir / "data" / "models"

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
    all_requests = []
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
        all_requests.append(request)

    # Load ML models
    try:
        priority_scorer = joblib.load(models_dir / "priority_scorer.joblib")
        duration_estimator = joblib.load(models_dir / "duration_estimator.joblib")
        feature_engineer = joblib.load(models_dir / "feature_engineer.joblib")
        ml_models = {
            'priority_scorer': priority_scorer,
            'duration_estimator': duration_estimator,
            'feature_engineer': feature_engineer
        }
    except FileNotFoundError:
        ml_models = None

    return road_network, crews, all_requests, ml_models, requests_df


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="APW-DTE Dashboard",
        page_icon="🚧",
        layout="wide"
    )

    st.title("🚧 Adaptive Public Works Dispatch & Triage Engine")
    st.markdown("Compare AI-powered dispatch optimization against baseline strategies")

    # Load data
    with st.spinner("Loading data..."):
        road_network, crews, all_requests, ml_models, requests_df = load_data()

    st.success(f"✓ Loaded {len(all_requests)} requests, {len(crews)} crews, road network with {road_network.number_of_nodes()} nodes")

    # Sidebar configuration
    st.sidebar.header("⚙️ Simulation Configuration")

    # Date range selection
    min_date = requests_df['time_reported'].min().date()
    max_date = requests_df['time_reported'].max().date()

    start_date = st.sidebar.date_input(
        "Start Date",
        value=min_date,
        min_value=min_date,
        max_value=max_date
    )

    num_days = st.sidebar.slider("Number of Days to Simulate", 1, 7, 1)

    # Dispatcher selection
    baseline_type = st.sidebar.selectbox(
        "Baseline Dispatcher",
        ["Nearest-Neighbor", "FIFO", "Priority-Based"]
    )

    # Run simulation button
    if st.sidebar.button("🚀 Run Simulation", type="primary"):
        # Set up simulation period
        start_time = datetime.combine(start_date, time(6, 0))
        end_time = start_time + timedelta(days=num_days)

        # Filter requests
        sim_requests = [
            r for r in all_requests
            if start_time <= r.time_reported < end_time
        ]

        st.info(f"Running simulation from {start_time} to {end_time} ({len(sim_requests)} requests)")

        # Create dispatchers
        if baseline_type == "FIFO":
            baseline = FIFODispatcher(road_network=road_network)
        elif baseline_type == "Priority-Based":
            baseline = PriorityDispatcher(road_network=road_network)
        else:
            baseline = NearestDispatcher(road_network=road_network)

        ai_dispatcher = ORToolsDispatcher(
            road_network=road_network,
            priority_weight=15.0,  # Higher priority weight for better differentiation
            search_time_limit=5,  # Balance between speed and solution quality
            max_requests_per_optimization=75  # Solve more requests for better optimization
        )

        # Run simulation with progress tracking and logs
        progress_bar = st.progress(0, text="Running baseline simulation...")
        status_text = st.empty()
        log_container = st.expander("Simulation Logs", expanded=True)
        log_placeholder = log_container.empty()

        # Shared log buffer
        log_lines = []

        def add_log(message):
            log_lines.append(message)
            # Keep last 50 lines
            if len(log_lines) > 50:
                log_lines.pop(0)
            log_placeholder.code("\n".join(log_lines), language="text")

        # Run baseline
        add_log("="*60)
        add_log("BASELINE DISPATCHER")
        add_log("="*60)
        progress_bar.progress(0.0, text="Running baseline simulation...")

        from apw_dte.simulation.engine import SimulationEngine
        baseline_engine = SimulationEngine(
            dispatcher=baseline,
            crews=crews,
            start_time=start_time,
            end_time=end_time,
            road_network=road_network,
            ml_models=None,
            verbose=False,
            reoptimize_interval_minutes=60,  # Re-optimize every hour instead of 30 min
            time_step_minutes=5  # Larger time steps for faster simulation
        )
        baseline_engine.load_requests(sim_requests)

        add_log(f"Starting baseline: {start_time} to {end_time}")
        add_log(f"Total requests: {len(sim_requests)}")

        # Run with periodic updates
        import time as time_module
        baseline_start = time_module.time()
        baseline_metrics = baseline_engine.run()
        baseline_time = time_module.time() - baseline_start

        add_log(f"Baseline complete: {baseline_metrics.completed_requests}/{baseline_metrics.total_requests} in {baseline_time:.1f}s")

        # Run AI
        add_log("")
        add_log("="*60)
        add_log("AI OPTIMIZER")
        add_log("="*60)
        progress_bar.progress(0.5, text="Running AI optimizer...")

        ai_engine = SimulationEngine(
            dispatcher=ai_dispatcher,
            crews=crews,
            start_time=start_time,
            end_time=end_time,
            road_network=road_network,
            ml_models=ml_models,
            verbose=False,
            reoptimize_interval_minutes=60,  # Re-optimize every hour instead of 30 min
            time_step_minutes=5,  # Larger time steps for faster simulation
            progress_callback=add_log  # Live progress updates
        )
        ai_engine.load_requests(sim_requests)

        add_log(f"Starting AI optimizer: {start_time} to {end_time}")

        ai_start = time_module.time()
        ai_metrics = ai_engine.run()
        ai_time = time_module.time() - ai_start

        add_log(f"AI complete: {ai_metrics.completed_requests}/{ai_metrics.total_requests} in {ai_time:.1f}s")
        add_log("")
        add_log(f"Performance: Baseline {baseline_metrics.avg_wait_time:.1f}min avg wait, AI {ai_metrics.avg_wait_time:.1f}min avg wait")
        add_log(f"Improvement: {((baseline_metrics.avg_wait_time - ai_metrics.avg_wait_time) / baseline_metrics.avg_wait_time * 100):.1f}% reduction in wait time")

        results = {
            'baseline': baseline_metrics,
            'ai': ai_metrics
        }

        progress_bar.progress(1.0, text="Simulation complete!")
        status_text.success(f"Simulation finished! Total time: {baseline_time + ai_time:.1f}s")

        # Store results in session state
        st.session_state['results'] = results
        st.session_state['baseline_type'] = baseline_type

    # Display results if available
    if 'results' in st.session_state:
        results = st.session_state['results']
        baseline_type = st.session_state['baseline_type']

        st.header("📊 Simulation Results")

        # Key metrics comparison
        col1, col2, col3, col4 = st.columns(4)

        baseline_metrics = results['baseline']
        ai_metrics = results['ai']

        with col1:
            st.metric(
                "Avg Wait Time (Baseline)",
                f"{baseline_metrics.avg_wait_time:.1f} min",
                delta=None
            )
            st.metric(
                "Avg Wait Time (AI)",
                f"{ai_metrics.avg_wait_time:.1f} min",
                delta=f"{ai_metrics.avg_wait_time - baseline_metrics.avg_wait_time:.1f} min",
                delta_color="inverse"
            )

        with col2:
            st.metric(
                "Completion Rate (Baseline)",
                f"{baseline_metrics.completion_rate:.1%}",
                delta=None
            )
            st.metric(
                "Completion Rate (AI)",
                f"{ai_metrics.completion_rate:.1%}",
                delta=f"{ai_metrics.completion_rate - baseline_metrics.completion_rate:.1%}"
            )

        with col3:
            st.metric(
                "Avg Travel/Request (Baseline)",
                f"{baseline_metrics.avg_travel_per_request:.1f} min",
                delta=None
            )
            st.metric(
                "Avg Travel/Request (AI)",
                f"{ai_metrics.avg_travel_per_request:.1f} min",
                delta=f"{ai_metrics.avg_travel_per_request - baseline_metrics.avg_travel_per_request:.1f} min",
                delta_color="inverse"
            )

        with col4:
            st.metric(
                "Priority Adherence (Baseline)",
                f"{baseline_metrics.priority_adherence:.1%}",
                delta=None
            )
            st.metric(
                "Priority Adherence (AI)",
                f"{ai_metrics.priority_adherence:.1%}",
                delta=f"{ai_metrics.priority_adherence - baseline_metrics.priority_adherence:.1%}"
            )

        # Detailed comparison
        st.subheader("📈 Detailed Comparison")

        comparison = compare_dispatchers(baseline_metrics, ai_metrics)

        # Wait time analysis
        if 'wait_time' in comparison:
            st.write("**Wait Time Analysis**")
            wt = comparison['wait_time']
            col1, col2, col3 = st.columns(3)
            col1.metric("Improvement", f"{wt['improvement_pct']:.1f}%")
            col2.metric("Statistical Significance", f"p = {wt['p_value']:.4f}")
            col3.metric("Significant?", "✓ Yes" if wt['significant'] else "✗ No")

        # Distribution plots
        st.subheader("📊 Wait Time Distributions")

        if baseline_metrics.wait_times and ai_metrics.wait_times:
            # Create histogram data
            fig = go.Figure()

            # Baseline histogram
            fig.add_trace(go.Histogram(
                x=baseline_metrics.wait_times,
                name=f'{baseline_type} Baseline',
                opacity=0.7,
                nbinsx=30,
                marker_color='#FF6B6B'
            ))

            # AI histogram
            fig.add_trace(go.Histogram(
                x=ai_metrics.wait_times,
                name='OR-Tools AI Optimizer',
                opacity=0.7,
                nbinsx=30,
                marker_color='#4ECDC4'
            ))

            # Update layout
            fig.update_layout(
                barmode='overlay',
                xaxis_title='Wait Time (minutes)',
                yaxis_title='Number of Requests',
                title='Wait Time Distribution Comparison',
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="right",
                    x=0.99
                ),
                height=400
            )

            st.plotly_chart(fig, use_container_width=True)

        # Summary stats table
        st.subheader("📋 Summary Statistics")
        summary_df = pd.DataFrame({
            'Metric': [
                'Total Requests',
                'Completed Requests',
                'Completion Rate',
                'Avg Wait Time (min)',
                'Median Wait Time (min)',
                'P95 Wait Time (min)',
                'Total Travel Time (min)',
                'Avg Travel per Request (min)',
                'Crew Utilization',
                'Neighborhood Disparity',
                'Priority Adherence'
            ],
            baseline_type: [
                baseline_metrics.total_requests,
                baseline_metrics.completed_requests,
                f"{baseline_metrics.completion_rate:.2%}",
                f"{baseline_metrics.avg_wait_time:.1f}",
                f"{baseline_metrics.median_wait_time:.1f}",
                f"{baseline_metrics.p95_wait_time:.1f}",
                f"{baseline_metrics.total_travel_time:.1f}",
                f"{baseline_metrics.avg_travel_per_request:.1f}",
                f"{baseline_metrics.crew_utilization:.2%}",
                f"{baseline_metrics.neighborhood_disparity:.2f}",
                f"{baseline_metrics.priority_adherence:.2%}"
            ],
            'OR-Tools AI': [
                ai_metrics.total_requests,
                ai_metrics.completed_requests,
                f"{ai_metrics.completion_rate:.2%}",
                f"{ai_metrics.avg_wait_time:.1f}",
                f"{ai_metrics.median_wait_time:.1f}",
                f"{ai_metrics.p95_wait_time:.1f}",
                f"{ai_metrics.total_travel_time:.1f}",
                f"{ai_metrics.avg_travel_per_request:.1f}",
                f"{ai_metrics.crew_utilization:.2%}",
                f"{ai_metrics.neighborhood_disparity:.2f}",
                f"{ai_metrics.priority_adherence:.2%}"
            ]
        })
        st.dataframe(summary_df, use_container_width=True)

    else:
        st.info("👈 Configure simulation parameters in the sidebar and click 'Run Simulation' to begin")


if __name__ == "__main__":
    main()
