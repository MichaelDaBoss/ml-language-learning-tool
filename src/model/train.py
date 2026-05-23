from typing import List, Dict, Optional, Tuple
import base64
import logging
from typing import List, Optional, Tuple, Dict
from datetime import datetime, timedelta
import pandas as pd

from model.trainer import PerCardTrainer
from util.db import run_qdb, update_db
from util.constant import SQL_DATE_FORMAT

logger = logging.getLogger(__name__)


logger = logging.getLogger(__name__)


def retrain_card_after_review(text_id: int):
    """Main entry point for retraining after a review."""
    logger.debug(f"Retraining card {text_id} after review")

    reviews = fetch_review_history(text_id)

    if not has_enough_reviews(reviews):
        apply_fallback_interval(
            text_id, reviews, reason="insufficient_reviews")
        return

    review_history = prepare_review_dataframe(reviews)

    if not has_unique_dates(review_history, text_id):
        apply_fallback_interval(text_id, reviews, reason="duplicate_dates")
        return

    trainer = PerCardTrainer(min_reviews=5)
    training_result = train_model_safely(trainer, review_history, text_id)

    if not training_result:
        apply_fallback_interval(text_id, reviews, reason="training_failed")
        return

    model_bytes, importance = training_result
    prediction_result = predict_interval_safely(
        trainer, model_bytes, review_history, text_id)

    if not prediction_result:
        apply_fallback_interval(text_id, reviews, reason="prediction_failed")
        return

    save_model_and_prediction(text_id, model_bytes,
                              importance, review_history, prediction_result)


def fetch_review_history(text_id: int) -> List:
    """Fetch review history from database."""
    reviews = run_qdb('getReviewHistory', {'text_id': text_id})
    logger.debug(
        f"Got review history({len(reviews)}) for card {text_id}")
    return reviews


def has_enough_reviews(reviews: List, min_reviews: int = 5) -> bool:
    """Check if we have enough reviews for model training."""
    return len(reviews) >= min_reviews


def prepare_review_dataframe(reviews: List) -> pd.DataFrame:
    logger.debug(
        "Converting to DataFrame and ensuring datetime conversion")

    review_history = pd.DataFrame(
        reviews, columns=['review_date', 'confidence'])

    def clean_date_string(date_val):
        if pd.isna(date_val):
            return date_val
        date_str = str(date_val)
        for tz in [
            ' GMT', 'UTC', 'EST', 'EDT', 'CST', 'CDT',
                'MST', 'MDT', 'PST', 'PDT']:
            date_str = date_str.replace(tz, '')
        import re
        date_str = re.sub(r'\s+[+-]\d{4}$', '', date_str)
        date_str = re.sub(r'\s+[+-]\d{2}:\d{2}$', '', date_str)
        return date_str.strip()

    review_history['review_date_clean'] = (
        review_history['review_date'].apply(clean_date_string))

    parsed_dates = []
    for date_str in review_history['review_date_clean']:
        try:
            for fmt in [
                '%Y-%m-%d %H:%M:%S',
                '%Y-%m-%d %H:%M:%S.%f',
                    '%Y-%m-%d']:
                try:
                    parsed = datetime.strptime(date_str, fmt)
                    parsed_dates.append(parsed)
                    break
                except ValueError:
                    continue
            else:
                parsed = pd.to_datetime(date_str, errors='coerce')
                parsed_dates.append(parsed)
        except Exception:
            parsed_dates.append(pd.NaT)

    review_history['review_date'] = parsed_dates
    review_history = review_history.drop('review_date_clean', axis=1)

    original_len = len(review_history)
    review_history = review_history.dropna(subset=['review_date'])

    if len(review_history) < original_len:
        logger.warning(
            f"Removed {original_len - len(review_history)} "
            "rows with invalid dates")

    if len(review_history) == 0:
        logger.error("No valid dates after cleaning!")
        return review_history

    review_history = review_history.drop_duplicates(
        subset=['review_date'], keep='last'
    ).sort_values('review_date')

    logger.debug(f"Processed {len(review_history)} valid review dates")
    return review_history


def has_unique_dates(
        review_history: pd.DataFrame,
        text_id: int,
        min_unique_dates: int = 3) -> bool:
    """Check if we have enough unique review dates."""
    if len(review_history) < min_unique_dates:
        logger.debug(
            f"Card {text_id}: only {len(review_history)} "
            "unique review dates, "
            f"need at least {min_unique_dates}"
        )
        return False
    return True


def train_model_safely(
        trainer: PerCardTrainer,
        review_history: pd.DataFrame,
        text_id: int) -> Optional[Tuple[bytes, Dict]]:
    """Train model with proper error handling."""
    logger.debug(f"Retraining existing model for card {text_id}")

    try:
        result = trainer.train_card_model(review_history)

        if result is None:
            logger.debug(f"Card {text_id}: model training returned None")
            return None

        if not (isinstance(result, tuple) and len(result) == 2):
            logger.error(
                f"Unexpected return type from "
                f"train_card_model: {type(result)}")
            return None

        return result

    except Exception as e:
        logger.error(f"Exception during model training: {e}")
        return None


def predict_interval_safely(
        trainer: PerCardTrainer,
        model_bytes: bytes,
        review_history: pd.DataFrame,
        text_id: int) -> Optional[int]:
    """Predict interval with proper error handling."""
    logger.debug("Predict next interval")

    try:
        predicted_interval = trainer.predict_interval(
            model_bytes, review_history)

        if not predicted_interval:
            logger.debug(
                f"Card {text_id}: prediction returned None/empty")
            return None

        interval_days = int(predicted_interval)
        logger.debug(
            f"Card {text_id}: predicted interval {interval_days} days")
        return interval_days

    except Exception as e:
        logger.error(f"Exception during prediction: {e}")
        return None


def save_model_and_prediction(
        text_id: int,
        model_bytes: bytes,
        importance: Dict,
        review_history: pd.DataFrame,
        predicted_interval: int):
    """Save the trained model and prediction to database."""
    logger.debug(
        "Encode bytes to base64 string for JSON serialization")
    model_base64 = base64.b64encode(model_bytes).decode('utf-8')

    update_db('model', {
        'where': {'text_id': text_id},
        'card_model': model_base64,
        'last_trained': datetime.now().strftime(SQL_DATE_FORMAT),
        'training_samples': len(review_history),
        'predicted_interval': predicted_interval,
        'predicted_review_date': (
            datetime.now() + timedelta(days=predicted_interval)
        ).strftime(SQL_DATE_FORMAT),
        'last_model_update': datetime.now().strftime(SQL_DATE_FORMAT)
    })

    log_feature_importance(text_id, importance)


def log_feature_importance(text_id: int, importance: Dict):
    """Log top feature importance for debugging."""
    if importance:
        top_features = sorted(
            importance.items(), key=lambda x: x[1], reverse=True
        )[:3]
        logger.debug(f"Top features for card {text_id}: {top_features}")


def apply_fallback_interval(
        text_id: int, reviews: List, reason: str = "unknown"):
    """Apply fallback interval when model can't be used."""
    logger.debug(f"Card {text_id}: using fallback due to {reason}")

    review_count = len(reviews) if reviews else 0
    interval_days = calculate_progressive_fallback(review_count)
    logger.debug(f"Interval: {interval_days}")
    predicted_review_date = (
        datetime.now() + timedelta(days=interval_days))
    logger.debug(f"Review Date: {predicted_review_date}")

    update_db('model', {
        'where': {'text_id': text_id},
        'predicted_interval': interval_days,
        'predicted_review_date': predicted_review_date.strftime(
            SQL_DATE_FORMAT),
        'last_model_update': datetime.now().strftime(SQL_DATE_FORMAT),
        'training_samples': review_count
    })

    logger.debug(
        f"Card {text_id}: fallback interval "
        f"{interval_days} days")


def calculate_progressive_fallback(review_count: int) -> int:
    """Calculate fallback interval based on review count."""
    fallback_map = {
        0: 1,   # Brand new card
        1: 1,   # After first review
        2: 2,   # After second review
        3: 3,   # After third review
        4: 5,   # After fourth review
    }

    # Use map if available, otherwise default to 1
    return fallback_map.get(review_count, 1)


def _set_fallback_interval(text_id: int, reviews):
    logger.debug("Using fallback interval calculation")

    import pandas as pd

    try:
        df = pd.DataFrame(
            reviews, columns=['review_date', 'confidence'])
        trainer = PerCardTrainer()
        confidences = df['confidence'].values
        interval_days = trainer.calculate_fallback_interval(
            confidences)
    except Exception as e:
        logger.error(f"Error calculating fallback interval: {e}")
        interval_days = 1.0

    predicted_review_date = (
        datetime.now() + timedelta(days=interval_days))

    update_db('model', {
        'where': {
            'text_id': text_id
        },
        'predicted_interval': interval_days,
        'predicted_review_date': predicted_review_date.strftime(
            SQL_DATE_FORMAT),
        'last_model_update': datetime.now().strftime(SQL_DATE_FORMAT),
        'training_samples': len(reviews)
    })

    logger.debug(
        f"Card {text_id}: fallback interval {interval_days} days")
