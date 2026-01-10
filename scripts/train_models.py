"""Train ML models for APW-DTE."""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from apw_dte.models.features import FeatureEngineer
from apw_dte.models.priority_scorer import PriorityScorer
from apw_dte.models.duration_estimator import DurationEstimator


def generate_synthetic_durations(df: pd.DataFrame) -> pd.Series:
    """
    Generate synthetic job durations with realistic feature dependencies.

    Args:
        df: DataFrame with service requests

    Returns:
        Series with durations in minutes
    """
    np.random.seed(42)
    durations = []

    # Base durations by category (in minutes)
    base_durations = {
        'pothole': 45,
        'streetlight': 30,
        'sign_damage': 25,
        'debris': 20,
        'graffiti': 35,
        'traffic_signal': 60
    }

    for _, row in df.iterrows():
        base = base_durations.get(row['category'], 30)

        # Add variability (but less noise for better learning)
        duration = np.random.normal(base, base * 0.15)

        # Weather modifier (clear signal)
        if row['weather_conditions'] in ['rain', 'snow']:
            duration *= 1.3
        elif row['weather_conditions'] == 'severe':
            duration *= 1.6

        # Time of day (rush hour takes longer due to traffic)
        hour = pd.to_datetime(row['time_reported']).hour
        if (7 <= hour <= 9) or (16 <= hour <= 18):
            duration *= 1.2

        # Winter makes everything take longer
        month = pd.to_datetime(row['time_reported']).month
        if month in [12, 1, 2]:
            duration *= 1.15

        # High escalation rate jobs take longer (more complex)
        if row['historical_escalation_rate'] > 0.5:
            duration *= 1.25

        # Ensure positive and reasonable
        duration = max(10, min(180, duration))

        durations.append(duration)

    return pd.Series(durations, index=df.index)


def main():
    """Train all ML models."""
    print("=" * 60)
    print("APW-DTE Model Training")
    print("=" * 60)

    # Load data
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    requests_path = data_dir / "service_requests.parquet"

    print("\n[1/5] Loading data...")
    df = pd.read_parquet(requests_path)
    print(f"  ✓ Loaded {len(df)} service requests")

    # Add synthetic durations
    print("\n[2/5] Generating synthetic durations...")
    df['synthetic_duration'] = generate_synthetic_durations(df)
    print(f"  ✓ Mean duration: {df['synthetic_duration'].mean():.1f} minutes")

    # Time-based train/test split (first 33 days train, last 7 days test)
    df['date'] = pd.to_datetime(df['time_reported']).dt.date
    unique_dates = sorted(df['date'].unique())
    split_idx = int(len(unique_dates) * 0.825)  # ~82.5% train
    split_date = unique_dates[split_idx]

    train_df = df[df['date'] < split_date].copy()
    test_df = df[df['date'] >= split_date].copy()

    print(f"\n  Train set: {len(train_df)} requests (days 1-{split_idx})")
    print(f"  Test set:  {len(test_df)} requests (days {split_idx+1}-{len(unique_dates)})")

    # Feature engineering
    print("\n[3/5] Engineering features...")
    feature_eng = FeatureEngineer()
    train_features = feature_eng.fit_transform(train_df)
    test_features = feature_eng.transform(test_df)

    feature_names = feature_eng.get_feature_names()
    print(f"  ✓ Created {len(feature_names)} features")

    # Prepare data for priority model
    X_train = train_features[feature_names]
    y_train_priority = train_df['escalation_event'].astype(int)
    X_test = test_features[feature_names]
    y_test_priority = test_df['escalation_event'].astype(int)

    # Train priority scorer
    print("\n[4/5] Training priority scoring model...")
    priority_model = PriorityScorer(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.02,
        num_leaves=127,
        random_state=42
    )

    priority_metrics = priority_model.train(
        X_train, y_train_priority,
        X_test, y_test_priority
    )

    print(f"  ✓ Train AUC: {priority_metrics['train_auc']:.4f}")
    print(f"  ✓ Test AUC:  {priority_metrics['val_auc']:.4f}")
    print(f"  ✓ Precision@10%: {priority_metrics['precision_at_10pct']:.4f}")

    # Save priority model
    models_dir = Path(__file__).parent.parent / "data" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    priority_model.save(models_dir / "priority_scorer.joblib")
    print(f"  ✓ Saved to {models_dir / 'priority_scorer.joblib'}")

    # Train duration estimator
    print("\n[5/5] Training duration estimation model...")
    y_train_duration = train_df['synthetic_duration']
    y_test_duration = test_df['synthetic_duration']

    duration_model = DurationEstimator(
        n_estimators=80,
        max_depth=5,
        learning_rate=0.05,
        random_state=42
    )

    duration_metrics = duration_model.train(
        X_train, y_train_duration,
        X_test, y_test_duration,
        train_quantiles=True
    )

    print(f"  ✓ Train RMSE: {duration_metrics['train_rmse']:.2f} min")
    print(f"  ✓ Test RMSE:  {duration_metrics['val_rmse']:.2f} min")
    print(f"  ✓ Test R²:    {duration_metrics['val_r2']:.4f}")
    print(f"  ✓ Test MAE:   {duration_metrics['val_mae']:.2f} min")

    # Save duration model
    duration_model.save(models_dir / "duration_estimator.joblib")
    print(f"  ✓ Saved to {models_dir / 'duration_estimator.joblib'}")

    # Save feature engineer
    import joblib
    joblib.dump(feature_eng, models_dir / "feature_engineer.joblib")
    print(f"  ✓ Saved feature engineer")

    print("\n" + "=" * 60)
    print("✓ Model training complete!")
    print("=" * 60)
    print(f"\nModel Performance Summary:")
    print(f"  Priority Scorer:")
    print(f"    - AUC: {priority_metrics['val_auc']:.4f} (target: > 0.75)")
    print(f"    - Precision@10%: {priority_metrics['precision_at_10pct']:.4f}")
    print(f"    - Status: {'✓ PASS' if priority_metrics['val_auc'] > 0.75 else '✗ FAIL'}")
    print(f"  Duration Estimator:")
    print(f"    - R²: {duration_metrics['val_r2']:.4f} (target: > 0.70)")
    print(f"    - RMSE: {duration_metrics['val_rmse']:.2f} min")
    print(f"    - Status: {'✓ PASS' if duration_metrics['val_r2'] > 0.70 else '✗ FAIL'}")
    print()


if __name__ == "__main__":
    main()
