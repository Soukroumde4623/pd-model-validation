"""Expected loss and Basel IRB risk weights."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def correlation(probability, asset_class: str):
    """Asset correlations of the Basel framework (CRE31)."""

    p = np.asarray(probability, float)

    if asset_class == "mortgage":
        return np.full_like(p, 0.15)

    if asset_class == "revolving":
        return np.full_like(p, 0.04)

    if asset_class == "other_retail":
        low, high, k = 0.03, 0.16, 35.0
    elif asset_class == "corporate":
        low, high, k = 0.12, 0.24, 50.0
    else:
        raise ValueError(f"unknown asset class: {asset_class}")

    w = np.expm1(-k * p) / np.expm1(-k)

    return low * w + high * (1 - w)


def risk_weight(probability, lgd: float, asset_class: str, maturity: float = 2.5):
    """Risk weight for non-defaulted exposures: 12.5 times the unexpected loss at 99.9%."""

    p = np.asarray(probability, float)
    r = correlation(p, asset_class)

    # Default rate in the 1-in-1000 year of the one-factor model.
    stressed = norm.cdf((norm.ppf(p) + np.sqrt(r) * norm.ppf(0.999)) / np.sqrt(1 - r))
    capital = lgd * (stressed - p)

    if asset_class == "corporate":
        # Maturity adjustment, for corporate exposures only.
        b = (0.11852 - 0.05478 * np.log(p)) ** 2
        capital = capital * (1 + (maturity - 2.5) * b) / (1 - 1.5 * b)

    return 12.5 * capital
