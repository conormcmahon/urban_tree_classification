"""Tests for calibration: pooled correctness model, cut-offs, Dirichlet calibration, metrics."""

import numpy as np
import scipy.special

from urban_tree_classification import calibration


def simulated_correctness(seed=0, count=20000):
    """Two groups with known logistic curves on logit confidence."""
    random = np.random.default_rng(seed)
    confidence = random.uniform(0.2, 0.999, count)
    group = np.where(random.random(count) < 0.5, "easy", "hard")
    intercept = np.where(group == "easy", 1.0, -1.0)
    probability = scipy.special.expit(intercept + 1.0 * calibration.logit(confidence))
    return confidence, group, random.random(count) < probability


def test_pooled_logistic_recovers_group_curves():
    confidence, group, correct = simulated_correctness()
    model = calibration.PooledLogistic(penalty=0.01).fit(confidence, group, correct)
    predicted = model.predict(np.array([0.5, 0.5]), np.array(["easy", "hard"]))
    np.testing.assert_allclose(predicted, scipy.special.expit([1.0, -1.0]), atol=0.04)


def test_large_penalty_pools_groups_to_shared_curve():
    confidence, group, correct = simulated_correctness()
    model = calibration.PooledLogistic(penalty=1e7).fit(confidence, group, correct)
    easy, hard = model.predict(np.array([0.5, 0.5]), np.array(["easy", "hard"]))
    assert abs(easy - hard) < 0.01


def test_confidence_for_target_inverts_predict():
    confidence, group, correct = simulated_correctness()
    model = calibration.PooledLogistic(penalty=1.0).fit(confidence, group, correct)
    cutoffs = model.confidence_for(0.95, np.array(["easy", "hard"]))
    np.testing.assert_allclose(model.predict(cutoffs, np.array(["easy", "hard"])), 0.95, atol=1e-6)
    assert cutoffs[0] < cutoffs[1]


def test_unknown_group_gets_shared_curve():
    confidence, group, correct = simulated_correctness()
    model = calibration.PooledLogistic(penalty=1.0).fit(confidence, group, correct)
    shared = scipy.special.expit(model.shared[0] + model.shared[1] * calibration.logit(0.7))
    np.testing.assert_allclose(model.predict(np.array([0.7]), np.array(["unseen"])), shared)


def test_covariates_are_used():
    random = np.random.default_rng(1)
    count = 20000
    confidence = random.uniform(0.3, 0.99, count)
    size = random.normal(0, 1, count)
    probability = scipy.special.expit(calibration.logit(confidence) + 1.5 * size)
    correct = random.random(count) < probability
    model = calibration.PooledLogistic(penalty=1.0).fit(confidence, np.zeros(count), correct, covariates=size)
    low, high = model.predict(np.array([0.7, 0.7]), np.zeros(2), covariates=np.array([-1.0, 1.0]))
    assert high - low > 0.3


def test_dirichlet_calibrator_adds_other_class_and_sums_to_one():
    random = np.random.default_rng(2)
    probabilities = random.dirichlet([1, 1, 1], 3000)
    labels = np.where(random.random(3000) < 0.2, "other", np.array(["a", "b", "c"])[probabilities.argmax(axis=1)])
    calibrator = calibration.DirichletCalibrator(penalty=1.0).fit(probabilities, labels)
    calibrated = calibrator.predict(probabilities)
    assert list(calibrator.classes) == ["a", "b", "c", "other"]
    np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)
    np.testing.assert_allclose(calibrated[:, 3].mean(), 0.2, atol=0.02)


def test_top_two_log_ratio():
    ratio = calibration.top_two_log_ratio(np.array([[0.6, 0.3, 0.1], [0.4, 0.4, 0.2]]))
    np.testing.assert_allclose(ratio, [np.log(2.0), 0.0])


def test_expected_calibration_error_zero_when_calibrated():
    random = np.random.default_rng(3)
    probability = random.uniform(0, 1, 200000)
    outcome = random.random(200000) < probability
    assert calibration.expected_calibration_error(probability, outcome) < 0.01
    np.testing.assert_allclose(calibration.expected_calibration_error(np.full(1000, 0.9), np.zeros(1000)), 0.9)


def test_choose_penalty_prefers_small_penalty_when_groups_differ():
    confidence, group, correct = simulated_correctness()
    tiles = np.arange(len(confidence)) % 40
    best, losses = calibration.choose_penalty(
        lambda penalty: calibration.PooledLogistic(penalty=penalty),
        lambda model, train: model.fit(confidence[train], group[train], correct[train]),
        lambda model, test: calibration.log_loss(model.predict(confidence[test], group[test]), correct[test]),
        [0.1, 1e7],
        tiles,
    )
    assert best == 0.1 and losses[0.1] < losses[1e7]


def test_set_level_cutoff_keeps_most_crowns_meeting_target():
    confidence = np.array([0.99, 0.95, 0.90, 0.80, 0.70, 0.60])
    correct = np.array([1, 1, 1, 0, 1, 0])
    # Kept-set precision from the top: 1, 1, 1, 0.75, 0.8, 0.67.
    assert calibration.set_level_cutoff(confidence, correct, 0.8) == 0.70
    assert calibration.set_level_cutoff(confidence, correct, 0.95) == 0.90
    assert np.isnan(calibration.set_level_cutoff(confidence, np.zeros(6), 0.5))


def test_set_level_cutoff_respects_ties():
    # Both crowns at 0.9 are kept together (precision 0.5), so 0.9 cannot meet 0.9.
    confidence = np.array([0.95, 0.9, 0.9])
    correct = np.array([1, 1, 0])
    assert calibration.set_level_cutoff(confidence, correct, 0.9) == 0.95
