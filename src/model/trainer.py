import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import logging
from typing import Optional, Tuple
import io

from model.features import extract_card_features

logger = logging.getLogger(__name__)


class PerCardTrainer:
    def __init__(self, min_reviews: int = 5):
        self.min_reviews = min_reviews

    def train_card_model(self, review_history: pd.DataFrame
                         ) -> Optional[Tuple[bytes, dict]]:
        """Train a model for a single card."""
        if len(review_history) < self.min_reviews:
            logger.debug(
                f"Need {self.min_reviews} reviews, have "
                f"{len(review_history)}")
            return None

        logger.debug("Extracting features for each review point")
        review_history = review_history.sort_values('review_date')

        X_train = []
        y_train = []
        sample_weights = []

        logger.debug(
            "Creating training examples from each review "
            "(except the last one)")

        for i in range(1, len(review_history)):
            # Use reviews up to i to predict the interval after review i
            past_reviews = review_history.iloc[:i+1]

            # Calculate the actual interval since last review
            current_date = past_reviews['review_date'].iloc[-1]
            previous_date = past_reviews['review_date'].iloc[-2]
            actual_interval = (
                current_date
                - previous_date).total_seconds() / (24 * 3600)

            # Skip training on same-day reviews (less than 12 hours)
            if actual_interval < 0.5:
                logger.debug(
                    f"Skipping training example: interval "
                    f"{actual_interval:.2f} days < 0.5")
                continue

            features = extract_card_features(past_reviews)

            if features:
                # Target: optimal interval based on confidence
                confidence = past_reviews['confidence'].iloc[-1]
                confidence_multiplier = self._get_confidence_multiplier(
                    confidence)

                # Apply complexity adjustment
                # (default to 1.0 if not available)
                complexity_adjustment = 1.0
                if 'type' in past_reviews.columns:
                    complexity_adjustment = (
                        self._get_complexity_adjustment(
                            past_reviews['type'].iloc[-1]))

                optimal_interval = (actual_interval * confidence_multiplier
                                    * complexity_adjustment)

                # Ensure minimum interval of 0.5 days for training
                optimal_interval = max(0.5, min(365, optimal_interval))

                X_train.append(list(features.values()))
                y_train.append(np.log(optimal_interval))

                # Weight training examples by interval length
                sample_weights.append(min(3.0, optimal_interval / 7.0))

                logger.debug(f"Training example {i}: "
                             f"interval={actual_interval:.2f}, "
                             f"confidence={confidence}, "
                             f"optimal={optimal_interval:.2f}")

        if len(X_train) < 3:
            logger.debug(
                f"Only {len(X_train)} training examples, "
                "need at least 3")
            return None

        logger.debug(f"Training with {len(X_train)} examples")

        # Train lightweight Random Forest
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        sample_weights = np.array(sample_weights)

        logger.debug("Scaling features")
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(X_train)

        logger.debug("Training model")
        model = RandomForestRegressor(
            n_estimators=50,        # Small forest for speed
            max_depth=5,
            min_samples_split=3,
            min_samples_leaf=1,     # Minimum samples per leaf
            max_features='sqrt',    # Number of features to consider
            random_state=42,
            n_jobs=1
        )
        model.fit(x_scaled, y_train, sample_weight=sample_weights)

        logger.debug("Calculating feature importance")
        feature_names = list(features.keys())
        importance = dict(zip(
            feature_names, model.feature_importances_))

        logger.debug("Serializing model and scaler")
        model_data = {
            'model': model,
            'scaler': scaler,
            'feature_names': feature_names,
            'n_samples': len(X_train),
            'trained_at': datetime.now()
        }

        logger.debug("Serializing to bytes")
        model_bytes = io.BytesIO()
        joblib.dump(model_data, model_bytes)
        model_bytes.seek(0)

        return (model_bytes.getvalue(), importance)

    def predict_interval(
            self,
            model_bytes: bytes,
            review_history: pd.DataFrame) -> Optional[int]:
        if len(review_history) < self.min_reviews:
            return None

        logger.debug("Loading model")
        model_bytes_io = io.BytesIO(model_bytes)
        model_data = joblib.load(model_bytes_io)

        model = model_data['model']
        scaler = model_data['scaler']
        feature_names = model_data['feature_names']

        logger.debug("Extracting features from full history")
        features = extract_card_features(review_history)
        if not features:
            return None

        logger.debug("Ensuring features are in same order")
        X = np.array([[features[name] for name in feature_names]])
        x_scaled = scaler.transform(X)

        logger.debug("Predicting log interval")
        pred_log = model.predict(x_scaled)[0]
        base_interval = int(np.exp(pred_log))

        # Apply reasonable bounds
        base_interval = max(1, min(90, base_interval))

        # Apply streak bonus for consecutive successes
        confidences = review_history['confidence'].values
        streak = self._get_consecutive_successes(confidences)
        avg_recent_confidence = (
            np.mean(confidences[-5:])
            if len(confidences) >= 5
            else np.mean(confidences))

        final_interval = base_interval

        # Boost interval for long streaks of high confidence
        if streak >= 5 and avg_recent_confidence >= 4.0:
            if streak > 10:
                bonus = min(2.0, 1.0 + (streak - 4) * 0.15)
            else:
                bonus = min(3.0, 1.0 + (streak - 4) * 0.3)
            final_interval = int(base_interval * bonus)
            logger.debug(f"Applied streak bonus: streak={streak}, "
                         f"bonus={bonus:.2f}, interval={base_interval} "
                         f"-> {final_interval}")

        # Ensure minimum interval for stable cards
        if avg_recent_confidence >= 4.0 and streak >= 3:
            # At least 3 days for stable cards
            final_interval = max(final_interval, 3)

        # Ensure maximum interval isn't too large
        final_interval = min(30, final_interval)

        logger.debug(f"Final prediction: base={base_interval}, "
                     f"final={final_interval}, streak={streak}, "
                     f"avg_conf={avg_recent_confidence:.2f}")

        return int(final_interval)

    def calculate_fallback_interval(
            self, confidences: np.ndarray) -> int:
        """Calculate interval based on consecutive successes."""
        consecutive = self._get_consecutive_successes(confidences)

        if consecutive <= 1:
            return 1
        elif consecutive == 2:
            return 2
        elif consecutive == 3:
            return 4
        elif consecutive == 4:
            return 7
        elif consecutive == 5:
            return 14
        else:
            return min(30, 14 * (consecutive - 4))

    def _get_confidence_multiplier(self, confidence: int) -> float:
        """Convert confidence 0-5 to interval multiplier."""
        mapping = {
            5: 3.0,   # Perfect -> triple interval
            4: 2.0,   # Good -> double
            3: 1.2,   # Difficult -> small increase
            2: 0.6,   # Wrong but recalled -> decrease
            1: 0.3,   # Wrong -> big decrease
            0: 0.1    # Complete blackout -> very short
        }
        return mapping.get(confidence, 1.0)

    def _get_complexity_adjustment(self, text_type: str) -> float:
        """Adjust interval based on word complexity."""
        mapping = {
            'noun': 1.0,
            'verb': 0.9,
            'adjective': 0.95,
            'adverb': 0.95,
            'phrase': 0.8,
            'idiom': 0.7
        }
        return mapping.get(text_type, 1.0)

    def _get_consecutive_successes(
            self, confidences: np.ndarray) -> int:
        count = 0
        for conf in reversed(confidences):
            if conf >= 3:
                count += 1
            else:
                break
        return count
