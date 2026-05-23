import numpy as np
import pandas as pd
from typing import Dict, Optional
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


def extract_card_features(
        review_history: pd.DataFrame) -> Optional[Dict]:
    """
    Extract features from a single card's review history.
    Returns None if not enough data.
    """
    if len(review_history) < 2:
        return None

    logger.debug(
        "Sorting by date and ensuring review_date is datetime")
    review_history = _prepare_review_history(review_history)

    confidences = review_history['confidence'].values
    review_dates = review_history['review_date'].values
    intervals = _calculate_intervals(review_dates)

    features = {}

    logger.debug("Adding basic statistics")
    _add_basic_stats(features, confidences)

    logger.debug("Adding interval statistics")
    _add_interval_stats(features, intervals)

    logger.debug("Adding performance patterns")
    _add_performance_patterns(features, confidences)

    logger.debug("Adding weighted metrics")
    _add_weighted_metrics(features, confidences, intervals)

    logger.debug("Adding stability and learning metrics")
    _add_stability_learning_metrics(
        features, confidences, intervals)

    logger.debug("Adding forgetting and consistency metrics")
    _add_forgetting_consistency_metrics(
        features, confidences, intervals)

    logger.debug("Adding last review metrics")
    _add_last_review_metrics(features, confidences)

    logger.debug("Adding long term trend")
    _add_long_term_trend(features, confidences)

    logger.debug("Adding failure recency")
    _add_failure_recency(features, confidences, review_dates)

    return features


def _prepare_review_history(
        review_history: pd.DataFrame) -> pd.DataFrame:
    """Sort by date and ensure review_date is datetime."""
    review_history = review_history.sort_values('review_date')
    if review_history['review_date'].dtype == 'object':
        review_history['review_date'] = pd.to_datetime(
            review_history['review_date'])
    return review_history


def _calculate_intervals(review_dates) -> np.ndarray:
    """Calculate intervals between reviews in days."""
    intervals = []
    for i in range(1, len(review_dates)):
        delta = review_dates[i] - review_dates[i-1]
        if hasattr(delta, 'total_seconds'):
            interval_days = delta.total_seconds() / (24 * 3600)
        else:
            interval_days = delta / np.timedelta64(1, 'D')
        intervals.append(interval_days)
    return np.array(intervals)


def _add_basic_stats(
        features: Dict, confidences: np.ndarray) -> None:
    """Add basic confidence statistics to features."""
    features['n_reviews'] = len(confidences)
    features['avg_confidence'] = np.mean(confidences)
    features['std_confidence'] = (
        np.std(confidences) if len(confidences) > 1 else 0
    )
    features['min_confidence'] = np.min(confidences)
    features['max_confidence'] = np.max(confidences)


def _add_interval_stats(
        features: Dict, intervals: np.ndarray) -> None:
    """Add interval statistics to features."""
    if len(intervals) > 0:
        features['avg_interval'] = np.mean(intervals)
        features['std_interval'] = (
            np.std(intervals) if len(intervals) > 1 else 0
        )
        features['min_interval'] = np.min(intervals)
        features['max_interval'] = np.max(intervals)
        features['last_interval'] = intervals[-1]
        features['interval_trend'] = (
            intervals[-1] / intervals[0]
            if intervals[0] > 0 else 1
        )
    else:
        features['avg_interval'] = 0
        features['std_interval'] = 0
        features['min_interval'] = 0
        features['max_interval'] = 0
        features['last_interval'] = 0
        features['interval_trend'] = 1


def _add_performance_patterns(
        features: Dict, confidences: np.ndarray) -> None:
    """Add performance pattern features."""
    features['recent_confidence'] = (
        np.mean(confidences[-3:]) if len(confidences) >= 3
        else confidences[-1]
    )
    features['confidence_trend'] = confidences[-1] - confidences[0]

    failures = confidences <= 2
    features['failure_count'] = np.sum(failures)
    features['failure_rate'] = np.sum(failures) / len(confidences)
    features['consecutive_successes'] = _get_consecutive_successes(
        confidences)


def _add_weighted_metrics(
        features: Dict,
        confidences: np.ndarray,
        intervals: np.ndarray) -> None:
    """Add weighted metrics where recent reviews matter more."""
    weights = np.exp(np.linspace(-1, 0, len(confidences)))
    weights = weights / weights.sum()
    features['weighted_confidence'] = np.sum(confidences * weights)

    if len(intervals) > 0:
        features['weighted_interval'] = np.sum(
            intervals * weights[1:]
        )


def _add_stability_learning_metrics(
        features: Dict,
        confidences: np.ndarray,
        intervals: np.ndarray) -> None:
    """Add stability score with emphasis on high confidences."""
    logger.debug(
        f"Add stability score and learning rate features. "
        f"Confidence: {confidences}")

    if len(intervals) > 0:
        # Square weights to emphasize high confidences
        stability_weights = (confidences[:-1] / 5.0) ** 2
        weight_sum = np.sum(stability_weights)

        if weight_sum > 0:
            stability_weights = stability_weights / weight_sum
            features['stability_score'] = np.average(
                intervals, weights=stability_weights
            )
        else:
            features['stability_score'] = 0
            logger.debug("No positive weights for stability score")
    else:
        features['stability_score'] = 0

    # Add streak-based multiplier
    consecutive_successes = _get_consecutive_successes(confidences)
    features['success_streak_multiplier'] = min(
        3.0, 1.0 + (consecutive_successes * 0.2))

    if len(confidences) >= 3:
        x = np.arange(len(confidences))
        slope = np.polyfit(x, confidences, 1)[0]
        features['learning_rate'] = slope
    else:
        features['learning_rate'] = 0


def _add_forgetting_consistency_metrics(
        features: Dict,
        confidences: np.ndarray,
        intervals: np.ndarray) -> None:
    """Add forgetting and consistency metrics."""
    if len(intervals) > 0 and len(confidences) > 1:
        features['forgetting_rate'] = (
            confidences[0] - confidences[-1]
        ) / (intervals.sum() + 1)
    else:
        features['forgetting_rate'] = 0

    if len(intervals) > 2:
        features['review_regularity'] = 1.0 / (
            1.0 + np.std(intervals) / (np.mean(intervals) + 0.1)
        )
    else:
        features['review_regularity'] = 0.5


def _add_last_review_metrics(
        features: Dict,
        confidences: np.ndarray) -> None:
    """Add last review metrics."""
    features['last_confidence'] = confidences[-1]
    features['second_last_confidence'] = (
        confidences[-2]
        if len(confidences) > 1
        else confidences[-1]
    )
    features['improvement_from_last'] = (
        confidences[-1] - (
            confidences[-2]
            if len(confidences) > 1
            else confidences[-1]
        )
    )


def _add_long_term_trend(
        features: Dict, confidences: np.ndarray) -> None:
    """Compare recent performance vs historical."""
    if len(confidences) >= 10:
        historical_avg = np.mean(confidences[:len(confidences)//2])
        recent_avg = np.mean(confidences[-5:])
        features['performance_trend'] = recent_avg - historical_avg
        features['historical_confidence'] = historical_avg
    else:
        features['performance_trend'] = 0
        features['historical_confidence'] = np.mean(confidences)


def _add_failure_recency(features, confidences, review_dates):
    """Add feature measuring how recent the last failure was."""
    # Find indices of failures (confidence < 3)
    failure_indices = np.nonzero(np.array(confidences) < 3)[0]

    if len(failure_indices) > 0:
        last_failure_idx = failure_indices[-1]
        last_failure_date = pd.Timestamp(
            review_dates[last_failure_idx])
        last_review_date = pd.Timestamp(review_dates[-1])

        # Now this returns a proper timedelta with total_seconds()
        days_since_failure = (
            last_review_date
            - last_failure_date).total_seconds() / (24 * 3600)

        features['days_since_last_failure'] = days_since_failure
        features['has_recent_failure'] = (
            1.0 if days_since_failure < 7 else 0.0)
    else:
        features['days_since_last_failure'] = 999.0  # No failures
        features['has_recent_failure'] = 0.0


def _get_consecutive_successes(confidences: np.ndarray) -> int:
    count = 0
    for conf in reversed(confidences):
        if conf >= 3:
            count += 1
        else:
            break
    return count
