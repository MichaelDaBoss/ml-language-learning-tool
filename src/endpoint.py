import logging
import os
import json
from datetime import datetime
from typing import Dict

from util.db import run_qdb, create_db
from util.constant import DEFAULT_ID
from util.formatter import single_word_result
from model.train import retrain_card_after_review

logger = logging.getLogger(__name__)


def next_card(params: Dict):
    logger.info(f"Getting next card for [{params}]")
    if 'confidence' in params:
        create_db('reviews', {
            'text_id': params['text_id'],
            'confidence': params['confidence']
        })
    if 'text_id' in params:
        retrain_card_after_review(params['text_id'])

    r = run_qdb('getModelDueCards', params)
    if len(r) == 0:
        logger.debug("No due cards returned")
        return {}
    return {**single_word_result(r)}


