"""Calibration of genus classifier confidence: per-crown correctness and genus composition.

Two kinds of calibration, both fit on out-of-fold classifier probabilities:

1. Correctness model (PooledLogistic): probability that a crown's predicted
   genus is right, given the classifier's top probability ("confidence")
   and optional covariates. Logistic regression with a shared curve plus an
   intercept and a slope (on logit confidence) for each predicted genus.
   The genus terms carry an L2 penalty, which shrinks small genera toward
   the shared curve: the MAP estimate of a random-effects (hierarchical)
   logistic model with fixed between-genus variance (penalty = 1 / (2 var)).
   Shared terms are unpenalized.

2. Full-vector calibration (DirichletCalibrator): multinomial logistic
   regression on the log class probabilities (Dirichlet calibration, Kull
   et al. 2019), with optional extra target classes such as "other genus"
   that the classifier cannot predict. Its probabilities can be summed over
   crowns to estimate genus composition.

Penalties are chosen by cross-validation grouped by spatial tile (choose_penalty),
since neighbouring crowns are not independent.
"""

import dataclasses

import numpy as np
import scipy.optimize
import scipy.special
import sklearn.linear_model
import sklearn.model_selection

PROBABILITY_FLOOR = 1e-6


def logit(probability):
    """Log-odds, with probabilities clipped away from 0 and 1."""
    probability = np.clip(np.asarray(probability, dtype=float), PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    return np.log(probability) - np.log1p(-probability)


def top_two_log_ratio(probabilities):
    """log(p1 / p2) of the two highest class probabilities per row (large = clear winner)."""
    ordered = np.sort(np.clip(probabilities, PROBABILITY_FLOOR, 1.0), axis=1)
    return np.log(ordered[:, -1]) - np.log(ordered[:, -2])


@dataclasses.dataclass
class PooledLogistic:
    """Logistic correctness model with penalized per-group intercepts and slopes.

    linear predictor = b0 + b1 * x + covariates @ c + a[group] + s[group] * x,
    where x is logit confidence; a and s carry the penalty.

    Attributes:
        penalty: L2 penalty on the group terms (in units of summed log loss).
        groups: group labels seen in fit (others get the shared curve only).
    """

    penalty: float = 10.0
    groups: np.ndarray = None
    shared: np.ndarray = None  # b0, b1, c...
    group_intercepts: np.ndarray = None
    group_slopes: np.ndarray = None
    covariate_mean: np.ndarray = None
    covariate_scale: np.ndarray = None

    def _covariates(self, covariates, count):
        if covariates is None:
            return np.zeros((count, 0))
        covariates = np.asarray(covariates, dtype=float).reshape(count, -1)
        return (covariates - self.covariate_mean) / self.covariate_scale

    def fit(self, confidence, group, correct, covariates=None):
        """Fit by penalized maximum likelihood (L-BFGS, analytic gradient)."""
        x = logit(confidence)
        count = len(x)
        if covariates is not None:
            covariates = np.asarray(covariates, dtype=float).reshape(count, -1)
            self.covariate_mean = covariates.mean(axis=0)
            self.covariate_scale = covariates.std(axis=0) + 1e-12
        shared_design = np.column_stack([np.ones(count), x, self._covariates(covariates, count)])
        self.groups, group_index = np.unique(np.asarray(group), return_inverse=True)
        group_count, shared_count = len(self.groups), shared_design.shape[1]
        y = np.asarray(correct, dtype=float)

        def loss_and_gradient(parameters):
            shared = parameters[:shared_count]
            intercepts = parameters[shared_count : shared_count + group_count]
            slopes = parameters[shared_count + group_count :]
            linear = shared_design @ shared + intercepts[group_index] + slopes[group_index] * x
            # Summed log loss: log(1 + e^z) - y z.
            loss = np.sum(np.logaddexp(0.0, linear) - y * linear)
            loss += self.penalty * (np.sum(intercepts**2) + np.sum(slopes**2))
            residual = scipy.special.expit(linear) - y
            gradient = np.concatenate(
                [
                    shared_design.T @ residual,
                    np.bincount(group_index, residual, group_count) + 2 * self.penalty * intercepts,
                    np.bincount(group_index, residual * x, group_count) + 2 * self.penalty * slopes,
                ]
            )
            return loss, gradient

        start = np.zeros(shared_count + 2 * group_count)
        result = scipy.optimize.minimize(loss_and_gradient, start, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.shared = result.x[:shared_count]
        self.group_intercepts = result.x[shared_count : shared_count + group_count]
        self.group_slopes = result.x[shared_count + group_count :]
        return self

    def _group_terms(self, group):
        position = {g: i for i, g in enumerate(self.groups)}
        index = np.array([position.get(g, -1) for g in np.asarray(group)])
        known = index >= 0
        intercepts = np.where(known, self.group_intercepts[np.maximum(index, 0)], 0.0)
        slopes = np.where(known, self.group_slopes[np.maximum(index, 0)], 0.0)
        return intercepts, slopes

    def predict(self, confidence, group, covariates=None):
        """Probability that each prediction is correct."""
        x = logit(confidence)
        shared_design = np.column_stack([np.ones(len(x)), x, self._covariates(covariates, len(x))])
        intercepts, slopes = self._group_terms(group)
        return scipy.special.expit(shared_design @ self.shared + intercepts + slopes * x)

    def confidence_for(self, target, group):
        """Confidence at which a group's predicted correctness reaches target (no covariates).

        Returns NaN where the group's slope is not positive (never reached).
        """
        intercepts, slopes = self._group_terms(group)
        intercept, slope = self.shared[0] + intercepts, self.shared[1] + slopes
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (logit(target) - intercept) / slope
        return np.where(slope > 0, scipy.special.expit(x), np.nan)


@dataclasses.dataclass
class DirichletCalibrator:
    """Multinomial logistic regression on log class probabilities.

    Attributes:
        penalty: L2 penalty on the weights (scikit-learn alpha, = 1 / C).
        classes: target class labels (may include classes the classifier lacks).
    """

    penalty: float = 1.0
    model: object = None

    def fit(self, probabilities, labels):
        self.model = sklearn.linear_model.LogisticRegression(alpha=self.penalty, max_iter=2000)
        self.model.fit(np.log(np.clip(probabilities, PROBABILITY_FLOOR, 1.0)), labels)
        return self

    @property
    def classes(self):
        return self.model.classes_

    def predict(self, probabilities):
        """Calibrated probabilities (rows sum to 1), columns in self.classes order."""
        return self.model.predict_proba(np.log(np.clip(probabilities, PROBABILITY_FLOOR, 1.0)))


def choose_penalty(make_model, fit, score, penalties, groups, fold_count=4):
    """Penalty with the best mean held-out score, folds grouped by `groups`.

    Args:
        make_model: penalty -> unfitted model.
        fit: (model, train indices) -> fitted model.
        score: (model, test indices) -> loss (lower is better).
        penalties: candidate penalties.
        groups: group label per row (e.g. spatial tile).

    Returns:
        (best penalty, dict penalty -> mean held-out loss).
    """
    splitter = sklearn.model_selection.GroupKFold(n_splits=fold_count)
    rows = np.arange(len(groups))
    losses = {}
    for penalty in penalties:
        fold_losses = [score(fit(make_model(penalty), train), test) for train, test in splitter.split(rows, groups=groups)]
        losses[penalty] = float(np.mean(fold_losses))
    return min(losses, key=losses.get), losses


def log_loss(probability, outcome):
    """Mean binary log loss."""
    probability = np.clip(probability, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    outcome = np.asarray(outcome, dtype=float)
    return float(-np.mean(outcome * np.log(probability) + (1 - outcome) * np.log1p(-probability)))


def expected_calibration_error(probability, outcome, bin_count=15):
    """Crown-weighted mean |predicted - observed| over equal-count probability bins."""
    order = np.argsort(probability)
    bins = np.array_split(order, bin_count)
    outcome = np.asarray(outcome, dtype=float)
    return float(sum(len(b) * abs(probability[b].mean() - outcome[b].mean()) for b in bins if len(b)) / len(probability))


def set_level_cutoff(confidence, correct, target):
    """Lowest confidence at which the crowns kept (confidence >= it) are, together, at least target correct.

    The genus-level rule: unlike a per-crown probability, it bounds the
    accuracy of the whole kept set, so it keeps more crowns. Among cut-offs
    meeting the target it takes the one that keeps the most crowns.

    Returns:
        The cut-off, or NaN if no cut-off reaches the target.
    """
    confidence = np.asarray(confidence, dtype=float)
    order = np.argsort(-confidence, kind="stable")
    ordered_confidence = confidence[order]
    precision = np.cumsum(np.asarray(correct, dtype=float)[order]) / np.arange(1, len(order) + 1)
    # A cut-off keeps every crown tied at it, so only the last crown of each tie can end a kept set.
    last_of_tie = np.append(ordered_confidence[1:] != ordered_confidence[:-1], True)
    meeting = np.flatnonzero((precision >= target) & last_of_tie)
    return float(ordered_confidence[meeting.max()]) if len(meeting) else np.nan
