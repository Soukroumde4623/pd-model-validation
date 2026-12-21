"""Build and validate the model: `pdmodel --out results`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import validation as v
from .capital import risk_weight
from .data import TARGET, build_features, load_raw
from .scorecard import RatingScale, Scorecard

LGD, CONVERSION = (
    0.75,
    0.50,
)  # assumptions: the dataset has no loss or drawdown information


def split(y: pd.Series, seed: int = 0) -> np.ndarray:
    """Stratified labels: 0 development (50%), 1 calibration (25%), 2 validation (25%)."""

    rng = np.random.default_rng(seed)
    label = np.empty(len(y), dtype=int)

    for value in (0, 1):
        rows = rng.permutation(np.flatnonzero(y.to_numpy() == value))
        cuts = [len(rows) // 2, 3 * len(rows) // 4]

        for k, part in enumerate(np.split(rows, cuts)):
            label[part] = k

    return label


def plot(report: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    share = report["clients"] / report["clients"].sum() * 100

    left.bar(report.index, share, color="#b6bcc6", width=0.7)
    left.set_title(
        "Clients per grade (% of validation sample)", loc="left", fontweight="bold"
    )

    low = v.beta.ppf(
        0.05, report["defaults"] + 0.5, report["clients"] - report["defaults"] + 0.5
    )
    high = v.beta.ppf(
        0.95, report["defaults"] + 0.5, report["clients"] - report["defaults"] + 0.5
    )
    mid = report["observed"]

    right.errorbar(
        report.index,
        mid * 100,
        yerr=np.array([mid - low, high - mid]) * 100,
        fmt="o",
        color="#1f2937",
        capsize=3,
        label="Observed, with 90% interval",
    )

    right.plot(
        report.index,
        report["pd_estimate"] * 100,
        "_",
        ms=22,
        mew=2.2,
        color="#2563eb",
        label="PD, best estimate",
    )

    right.plot(
        report.index,
        report["pd_final"] * 100,
        "_",
        ms=22,
        mew=2.2,
        color="#d97706",
        label="PD with margin",
    )

    right.set_title("Default rate per grade (%)", loc="left", fontweight="bold")
    right.legend(frameon=False)

    for ax in (left, right):
        ax.set_xticks(report.index)
        ax.set_xlabel("Grade, from best to worst")
        ax.grid(axis="y", color="#e5e7eb", lw=0.7)
        ax.set_axisbelow(True)

    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--out", default="results")
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    out = Path(args.out)

    out.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    features, y = build_features(raw), raw[TARGET]
    label = split(y, args.seed)
    parts = [(features[label == k], y[label == k].to_numpy()) for k in range(3)]
    (x_dev, y_dev), (x_cal, y_cal), (x_val, y_val) = parts

    card = Scorecard.fit(x_dev, y_dev)
    table = card.coefficients.copy()
    table["information_value"] = [np.nan] + [
        card.binnings[f].information_value for f in card.features
    ]

    table.to_csv(out / "scorecard.csv", float_format="%.5f")
    print(f"{len(y)} clients, default rate {y.mean():.1%}\n")
    print(table.round(4).to_string(), "\n")

    scale = RatingScale.fit(card.predict(x_cal), y_cal)
    p_val = card.predict(x_val)
    grade = scale.assign(p_val)
    report = v.grade_report(grade, y_val, scale.pd_estimate, scale.pd_final)

    report.to_csv(out / "grades.csv", float_format="%.5f")
    print(report.round(4).to_string(), "\n")

    challenger = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=150, max_leaf_nodes=15, random_state=0
    ).fit(x_dev, y_dev)
    share_cal = np.bincount(scale.assign(card.predict(x_cal))) / len(y_cal)
    share_val = report["clients"] / len(y_val)
    counts = report["defaults"], report["clients"]
    summary = {}

    for name, score in (
        ("AUC development", v.auc(card.predict(x_dev), y_dev)),
        ("AUC validation", v.auc(p_val, y_val)),
        ("AUC validation, grades only", v.auc(grade, y_val)),
        (
            "AUC validation, boosting challenger",
            v.auc(challenger.predict_proba(x_val)[:, 1], y_val),
        ),
    ):
        summary[name] = f"{score[0]:.3f} ({score[1]:.3f} to {score[2]:.3f})"

    summary["Kolmogorov-Smirnov"] = f"{v.kolmogorov_smirnov(p_val, y_val):.3f}"
    summary["Hosmer-Lemeshow p-value"] = (
        f"{v.hosmer_lemeshow(*counts, scale.pd_estimate)[1]:.3f}"
    )
    summary["Brier score"] = f"{np.mean((p_val - y_val) ** 2):.4f}"
    summary["Stability index"] = f"{v.stability_index(share_cal, share_val):.4f}"
    summary["Herfindahl index"] = f"{v.herfindahl(share_val):.3f}"

    pd.Series(summary, name="value").to_csv(out / "summary.csv")
    print(pd.Series(summary).to_string(), "\n")

    people = raw[label == 2]

    groups = {
        "Men": people["SEX"] == 1,
        "Women": people["SEX"] == 2,
        "Under 30": people["AGE"] < 30,
        "30 to 49": people["AGE"].between(30, 49),
        "50 and over": people["AGE"] >= 50,
        "Limit below median": people["LIMIT_BAL"] < raw["LIMIT_BAL"].median(),
        "Limit above median": people["LIMIT_BAL"] >= raw["LIMIT_BAL"].median(),
    }

    rows = {}

    for name, mask in groups.items():
        m = mask.to_numpy()
        predicted = scale.pd_estimate[grade[m]].mean()

        rows[name] = {
            "clients": m.sum(),
            "observed": y_val[m].mean(),
            "predicted": predicted,
            "p_value": float(v.jeffreys_p_value(y_val[m].sum(), m.sum(), predicted)),
            "auc": v.auc(p_val[m], y_val[m])[0],
        }

    segments = pd.DataFrame(rows).T

    segments.to_csv(out / "segments.csv", float_format="%.4f")
    print(segments.round(3).to_string(), "\n")

    bill = np.clip(people["BILL_AMT1"], 0, None)
    exposure = (bill + CONVERSION * np.maximum(people["LIMIT_BAL"] - bill, 0)).to_numpy(
        float
    )
    client_pd = scale.pd_final[grade]
    weight = risk_weight(client_pd, LGD, "revolving")

    capital = pd.Series(
        {
            "Exposure (million TWD)": exposure.sum() / 1e6,
            "Expected loss rate": np.average(client_pd * LGD, weights=exposure),
            "Average IRB risk weight": np.average(weight, weights=exposure),
        }
    )

    capital.to_csv(out / "capital.csv", header=["value"], float_format="%.4f")
    print(capital.round(3).to_string())
    plot(report, out / "grades.png")


if __name__ == "__main__":
    main()
