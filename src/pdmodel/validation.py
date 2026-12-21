"""Validation tests: discrimination, calibration, stability, concentration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta, chi2, norm, rankdata

# -----------------------------------------------------------------------------
# Discrimination
# -----------------------------------------------------------------------------


def auc(score, y, level: float = 0.95) -> tuple[float, float, float]:
    """Area under the ROC curve with the confidence interval of DeLong et al. (1988)."""

    score, y = np.asarray(score, float), np.asarray(y).astype(bool)
    bad, good = score[y], score[~y]
    m, n = len(bad), len(good)

    # DeLong: variance of the AUC from the placement of each client.
    ranks = rankdata(np.r_[bad, good])
    over_good = (ranks[:m] - rankdata(bad)) / n  # share of goods below each bad
    under_bad = 1.0 - (ranks[m:] - rankdata(good)) / m  # share of bads above each good
    value = over_good.mean()
    error = np.sqrt(over_good.var(ddof=1) / m + under_bad.var(ddof=1) / n)
    width = norm.isf((1 - level) / 2) * error

    return float(value), float(value - width), float(value + width)


def kolmogorov_smirnov(score, y) -> float:
    score, y = np.asarray(score, float), np.asarray(y)
    grid = np.unique(score)
    bad = np.searchsorted(np.sort(score[y == 1]), grid, side="right") / (y == 1).sum()
    good = np.searchsorted(np.sort(score[y == 0]), grid, side="right") / (y == 0).sum()

    return float(np.abs(good - bad).max())


# -----------------------------------------------------------------------------
# Calibration
# -----------------------------------------------------------------------------


def jeffreys_p_value(defaults, count, probability):
    """One-sided test used by the ECB: a small value means the PD is too low."""
    return beta.cdf(
        probability,
        np.asarray(defaults) + 0.5,
        np.asarray(count) - np.asarray(defaults) + 0.5,
    )


def hosmer_lemeshow(defaults, count, probability) -> tuple[float, float]:
    """Joint calibration test over all grades, for PDs set on another sample."""

    defaults, count, probability = map(np.asarray, (defaults, count, probability))
    expected = count * probability
    statistic = ((defaults - expected) ** 2 / (expected * (1 - probability))).sum()

    return float(statistic), float(chi2.sf(statistic, len(count)))


# -----------------------------------------------------------------------------
# Stability and concentration
# -----------------------------------------------------------------------------


def stability_index(reference_share, current_share) -> float:
    """Population stability index. Usual reading: below 0.10 stable, above 0.25 shifted."""

    a, b = np.asarray(reference_share, float), np.asarray(current_share, float)

    return float(((b - a) * np.log(b / a)).sum())


def herfindahl(share) -> float:
    """Concentration in grades: 0 when evenly spread, 1 when everybody is in one grade."""

    share = np.asarray(share, float)
    k = len(share)

    return float((k * (share**2).sum() - 1) / (k - 1))


# -----------------------------------------------------------------------------
# Report
# -----------------------------------------------------------------------------


def grade_report(grade, y, pd_estimate, pd_final) -> pd.DataFrame:
    grade, y = np.asarray(grade), np.asarray(y)
    k = len(pd_estimate)
    count = np.bincount(grade, minlength=k)
    defaults = np.bincount(grade, weights=y, minlength=k).astype(int)

    return pd.DataFrame(
        {
            "clients": count,
            "defaults": defaults,
            "observed": defaults / count,
            "pd_estimate": pd_estimate,
            "pd_final": pd_final,
            "p_estimate": jeffreys_p_value(defaults, count, pd_estimate),
            "p_final": jeffreys_p_value(defaults, count, pd_final),
        },
        index=pd.RangeIndex(1, k + 1, name="grade"),
    )
