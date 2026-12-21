import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from pdmodel import validation as v
from pdmodel.capital import risk_weight
from pdmodel.data import STATUS, TARGET, build_features
from pdmodel.scorecard import Binning, RatingScale, Scorecard, fit_logistic


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(20_000, 3)), columns=["a", "b", "noise"])
    p = 1 / (1 + np.exp(2.0 - 1.0 * x["a"] + 0.6 * x["b"]))

    return x, (rng.random(len(x)) < p).astype(int).to_numpy(), p.to_numpy()


# Data


def test_features_from_one_client():
    row = {
        "LIMIT_BAL": 1000,
        "SEX": 1,
        "EDUCATION": 1,
        "MARRIAGE": 1,
        "AGE": 40,
        TARGET: 0,
    }

    row |= dict(zip(STATUS, [2, 0, -1, 1, -2, 0], strict=True))
    row |= {
        f"BILL_AMT{i}": b for i, b in enumerate([500, 400, 300, 200, 100, 0], start=1)
    }
    row |= {f"PAY_AMT{i}": p for i, p in enumerate([100, 100, 50, 0, 0, 999], start=1)}
    f = build_features(pd.DataFrame([row])).iloc[0]
    assert (f["latest_delay"], f["worst_delay"], f["months_late"]) == (2, 2, 2)
    assert f["utilisation"] == 0.5 and f["average_utilisation"] == pytest.approx(0.25)
    assert f["payment_ratio"] == pytest.approx(
        250 / 1000
    )  # the oldest payment is left out


# Scorecard


def test_binning_is_monotonic_and_large_enough(sample):
    x, y, _ = sample

    for name, sign in (("a", 1), ("b", -1)):
        b = Binning.fit(x[name], y)
        assert len(b.woe) > 3 and np.all(sign * np.diff(b.woe) > 0)
        counts = pd.Series(b.transform(x[name])).value_counts()
        assert counts.min() >= 0.05 * len(y) and len(counts) == len(b.woe)

    assert Binning.fit(x["noise"], y).information_value < 0.01


def test_woe_equals_the_log_odds_gap(sample):
    x, y, _ = sample
    b = Binning.fit(x["a"], y)
    worst = x["a"].to_numpy() > b.edges[-2]
    gap = np.log(y[worst].mean() / (1 - y[worst].mean())) - np.log(
        y.mean() / (1 - y.mean())
    )
    assert b.woe[-1] == pytest.approx(gap)


def test_binning_handles_unseen_and_discrete_values():
    x = np.r_[np.zeros(900), np.ones(100)]
    y = np.r_[np.tile([1, 0, 0, 0, 0, 0, 0, 0, 0], 100), np.tile([1, 0], 50)]
    b = Binning.fit(x, y)
    assert len(b.woe) == 2
    np.testing.assert_allclose(b.transform([-5, 0, 1, 99]), b.woe[[0, 0, 1, 1]])


def test_logistic_regression_matches_a_general_optimiser(sample):
    x, y, _ = sample
    design = np.column_stack([np.ones(len(x)), x])

    def loss(theta):
        z = design @ theta
        return np.mean(np.logaddexp(0, z) - y * z)

    theta, _ = fit_logistic(x.to_numpy(), y)
    np.testing.assert_allclose(
        theta, minimize(loss, np.zeros(4), tol=1e-10).x, atol=1e-4
    )


def test_scorecard_drops_noise_and_ranks_like_the_true_model(sample):
    x, y, p = sample
    card = Scorecard.fit(x, y)
    assert set(card.features) == {"a", "b"}
    assert (card.coefficients["coefficient"].iloc[1:] > 0).all()
    assert v.auc(card.predict(x), y)[0] > v.auc(p, y)[0] - 0.01
    assert np.corrcoef(card.points(x), card.log_odds(x))[0, 1] == pytest.approx(-1)


def test_rating_scale_is_ordered_and_conservative(sample):
    _, y, p = sample
    scale = RatingScale.fit(p, y)
    assert np.all(np.diff(scale.pd_estimate) > 0)
    assert np.all(scale.pd_final > scale.pd_estimate)
    grade = scale.assign(p)
    assert np.bincount(grade).min() >= 0.05 * len(y)
    observed = [y[grade == g].mean() for g in range(len(scale.pd_estimate))]

    np.testing.assert_allclose(observed, scale.pd_estimate)


# Validation


def test_auc_matches_scikit_learn_with_ties(sample):
    _, y, p = sample
    assert v.auc(np.round(p, 2), y)[0] == pytest.approx(
        roc_auc_score(y, np.round(p, 2))
    )


def test_delong_interval_has_the_right_coverage():
    rng = np.random.default_rng(1)
    from scipy.stats import norm

    truth, hits = norm.cdf(1 / np.sqrt(2)), 0
    y = np.r_[np.ones(60), np.zeros(200)]

    for _ in range(600):
        _, low, high = v.auc(rng.normal(size=260) + y, y)
        hits += low <= truth <= high

    assert 0.92 < hits / 600 < 0.975


def test_kolmogorov_smirnov_extremes():
    y = np.r_[np.ones(50), np.zeros(50)]
    assert v.kolmogorov_smirnov(y, y) == 1.0
    assert v.kolmogorov_smirnov(np.ones(100), y) == 0.0


def test_jeffreys_test_has_the_right_size_and_power():
    rng = np.random.default_rng(2)
    d = rng.binomial(1000, 0.1, size=20_000)
    assert np.mean(v.jeffreys_p_value(d, 1000, 0.10) < 0.05) == pytest.approx(
        0.05, abs=0.015
    )
    assert np.mean(v.jeffreys_p_value(d, 1000, 0.07) < 0.05) > 0.9


def test_hosmer_lemeshow_has_the_right_size():
    rng = np.random.default_rng(3)
    n, p = np.full(6, 800), np.array([0.03, 0.06, 0.1, 0.2, 0.4, 0.6])
    values = [v.hosmer_lemeshow(rng.binomial(n, p), n, p)[1] for _ in range(4000)]
    assert np.mean(np.array(values) < 0.05) == pytest.approx(0.05, abs=0.015)


def test_stability_and_concentration():
    assert v.stability_index([0.5, 0.5], [0.5, 0.5]) == 0
    assert v.stability_index([0.5, 0.5], [0.8, 0.2]) > 0.25
    assert v.herfindahl([0.25] * 4) == pytest.approx(0)
    assert v.herfindahl([1, 0, 0]) == pytest.approx(1)


# Capital


def test_risk_weights_match_the_basel_illustrations():
    """Published examples for LGD 45%, PD 1% (Basel II, annex 5, without the 1.06 factor)."""

    assert risk_weight(0.01, 0.45, "corporate") * 100 == pytest.approx(92.32, abs=0.01)
    assert risk_weight(0.01, 0.45, "mortgage") * 100 == pytest.approx(56.40, abs=0.01)
    assert risk_weight(0.01, 0.45, "other_retail") * 100 == pytest.approx(
        45.77, abs=0.01
    )


def test_unknown_asset_class_is_refused():
    with pytest.raises(ValueError):
        risk_weight(0.01, 0.45, "sovereigns")
