"""Weight-of-evidence binning, logistic regression and rating scale."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta, norm

# -----------------------------------------------------------------------------
# Weight-of-evidence binning
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Binning:
    """Monotonic bins of one feature. Bin i covers (edges[i], edges[i + 1]]."""

    edges: np.ndarray
    woe: np.ndarray  # log odds of default in the bin minus overall log odds
    information_value: float

    def transform(self, x) -> np.ndarray:
        return self.woe[
            np.searchsorted(self.edges[1:-1], np.asarray(x, float), side="left")
        ]

    @classmethod
    def fit(cls, x, y, max_bins: int = 20, min_share: float = 0.05) -> Binning:
        x, y = np.asarray(x, dtype=float), np.asarray(y)

        # Start from fine quantile bins.
        cuts = np.unique(np.quantile(x, np.linspace(0, 1, max_bins + 1)[1:-1]))
        cuts = cuts[cuts < x.max()]
        code = np.searchsorted(cuts, x, side="left")
        count = np.bincount(code, minlength=len(cuts) + 1).astype(float)
        bad = np.bincount(code, weights=y, minlength=len(cuts) + 1)
        upper = np.r_[cuts, np.inf]
        keep = count > 0
        bins = [list(b) for b in zip(count[keep], bad[keep], upper[keep], strict=True)]

        # Direction of the relation, taken from the ranks.
        rising = np.corrcoef(x.argsort().argsort(), y)[0, 1] >= 0

        def merge(i: int) -> None:
            right = bins.pop(i + 1)
            bins[i] = [bins[i][0] + right[0], bins[i][1] + right[1], right[2]]

        while len(bins) > 1:
            rate = np.array([b[1] / b[0] for b in bins])
            step = np.diff(rate) if rising else -np.diff(rate)

            small = [
                i
                for i, b in enumerate(bins)
                if b[0] < min_share * len(x) or b[1] == 0 or b[1] == b[0]
            ]

            if np.any(step <= 0):
                merge(int(np.argmin(step)))
            elif small:
                i = small[0]
                gaps = np.abs(np.diff(rate))

                merge(
                    i
                    if i == 0 or (i < len(bins) - 1 and gaps[i] < gaps[i - 1])
                    else i - 1
                )
            else:
                break

        count, bad, upper = (np.array(v) for v in zip(*bins, strict=True))

        # Weight of evidence and information value of the final bins.
        share_bad = bad / bad.sum()
        share_good = (count - bad) / (count - bad).sum()

        if len(count) == 1:
            return cls(np.array([-np.inf, np.inf]), np.zeros(1), 0.0)

        woe = np.log(share_bad / share_good)

        return cls(
            np.r_[-np.inf, upper], woe, float(((share_bad - share_good) * woe).sum())
        )


# -----------------------------------------------------------------------------
# Scorecard
# -----------------------------------------------------------------------------


def fit_logistic(x: np.ndarray, y: np.ndarray, tol: float = 1e-10):
    """Maximum likelihood by Newton's method. Returns coefficients and standard errors."""

    design = np.column_stack([np.ones(len(x)), x])
    theta = np.zeros(design.shape[1])

    for _ in range(100):
        # Newton step: inverse information matrix times the score.
        p = 1.0 / (1.0 + np.exp(-design @ theta))
        information = (design * (p * (1 - p))[:, None]).T @ design
        step = np.linalg.solve(information, design.T @ (y - p))
        theta += step

        if np.abs(step).max() < tol:
            return theta, np.sqrt(np.diag(np.linalg.inv(information)))

    raise RuntimeError("logistic regression did not converge")


@dataclass(frozen=True)
class Scorecard:
    binnings: dict[str, Binning]
    coefficients: (
        pd.DataFrame
    )  # coefficient, standard error and p-value, intercept first

    @property
    def features(self) -> list[str]:
        return list(self.coefficients.index[1:])

    def log_odds(self, features: pd.DataFrame) -> np.ndarray:
        beta_ = self.coefficients["coefficient"]
        woe = [
            self.binnings[f].transform(features[f]) * beta_[f] for f in self.features
        ]

        return beta_.iloc[0] + np.sum(woe, axis=0)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.log_odds(features)))

    def points(self, features: pd.DataFrame) -> np.ndarray:
        """Score: 600 points at odds of 30 good to 1 bad, 20 points double the odds."""

        factor = 20 / np.log(2)

        return 600 - factor * (self.log_odds(features) + np.log(30))

    @classmethod
    def fit(cls, features: pd.DataFrame, y, min_iv: float = 0.02, level: float = 0.05):
        """Backward elimination of features with a negative or insignificant coefficient.

        With WOE inputs every coefficient should be positive. A negative one is a sign of
        collinearity and would make the scorecard contradict the observed default rates.
        """

        y = np.asarray(y, dtype=float)
        binnings = {f: Binning.fit(features[f], y) for f in features}
        active = [f for f in features if binnings[f].information_value >= min_iv]

        while active:
            x = np.column_stack([binnings[f].transform(features[f]) for f in active])
            theta, error = fit_logistic(x, y)
            z = theta[1:] / error[1:]  # smallest z first: negative, then insignificant

            if z.min() > norm.isf(level / 2):
                table = pd.DataFrame(
                    {
                        "coefficient": theta,
                        "std_error": error,
                        "p_value": 2 * norm.sf(np.abs(theta / error)),
                    },
                    index=["intercept", *active],
                )

                return cls(binnings, table)

            active.pop(int(np.argmin(z)))

        raise ValueError("no usable feature")


# -----------------------------------------------------------------------------
# Rating scale
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RatingScale:
    """Grades ordered from best to worst. Grade i covers (bounds[i], bounds[i + 1]]."""

    bounds: np.ndarray
    pd_estimate: np.ndarray  # observed default rate, the best estimate
    pd_final: np.ndarray  # with a margin of conservatism for estimation error

    def assign(self, probability) -> np.ndarray:
        return np.searchsorted(self.bounds[1:-1], np.asarray(probability), side="left")

    @classmethod
    def fit(
        cls,
        probability,
        y,
        start: int = 20,
        min_share: float = 0.05,
        level: float = 0.05,
        confidence: float = 0.90,
    ) -> RatingScale:
        """Merge score quantiles until neighbouring grades have clearly different default rates."""

        probability, y = np.asarray(probability), np.asarray(y)

        # Start from score quantiles, then merge neighbours.
        cuts = np.unique(np.quantile(probability, np.linspace(0, 1, start + 1)[1:-1]))
        code = np.searchsorted(cuts, probability, side="left")
        count = np.bincount(code, minlength=len(cuts) + 1).astype(float)
        bad = np.bincount(code, weights=y, minlength=len(cuts) + 1)
        upper = np.r_[cuts, np.inf]
        keep = count > 0
        grades = [
            list(g) for g in zip(count[keep], bad[keep], upper[keep], strict=True)
        ]

        while len(grades) > 1:
            n, d, _ = (np.array(v) for v in zip(*grades, strict=True))

            # Two-sample test between neighbouring grades.
            pooled = (d[1:] + d[:-1]) / (n[1:] + n[:-1])
            spread = np.sqrt(
                np.maximum(pooled * (1 - pooled), 1e-12) * (1 / n[1:] + 1 / n[:-1])
            )
            z = np.diff(d / n) / spread
            small = np.minimum(n[1:], n[:-1]) < min_share * len(y)

            if z.min() > norm.isf(level) and not small.any():
                break

            i = int(np.argmin(np.where(small, z - 1e6, z)))
            right = grades.pop(i + 1)
            grades[i] = [grades[i][0] + right[0], grades[i][1] + right[1], right[2]]

        n, d, upper = (np.array(v) for v in zip(*grades, strict=True))

        # Upper bound of the default rate: the margin of conservatism.
        final = beta.ppf(confidence, d + 0.5, n - d + 0.5)

        return cls(np.r_[-np.inf, upper], d / n, final)
