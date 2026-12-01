"""The multilingual cut is the one that matches the English model's 0.9 decisions."""

import numpy as np

from amon.data.calibrate import best_threshold, top_english_pairs


def test_best_threshold_shifts_with_the_multilingual_scores():
    english = np.array([0.95, 0.92, 0.88, 0.40, 0.20])
    multi = english - 0.05
    threshold, agreement = best_threshold(english, multi, cut=0.9)
    assert agreement == 1.0
    assert round(threshold, 3) == 0.831


def test_recorded_threshold_matches_the_calibration():
    import yaml

    data = yaml.safe_load(open("configs/data.yaml"))
    models = yaml.safe_load(open("configs/models.yaml"))
    assert data["dedup"]["multilingual_cosine"] == 0.913
    assert data["dedup"]["multilingual_agreement"] == 0.9179
    assert models["dedup_multilingual"]["revision"] == "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"


def test_top_english_pairs_keeps_the_highest_scores():
    cosine = np.array(
        [
            [1.0, 0.2, 0.9],
            [0.2, 1.0, 0.4],
            [0.9, 0.4, 1.0],
        ]
    )
    index, scores = top_english_pairs(cosine, 2)
    assert scores.tolist() == [0.9, 0.4]
    assert len(index) == 2
