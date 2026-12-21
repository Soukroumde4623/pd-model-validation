"""Credit card clients in Taiwan, 2005 (UCI Machine Learning Repository, dataset 350)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = (
    "https://raw.githubusercontent.com/csinva/imodels-data/master/"
    "data/credit_card/UCI_Credit_Card.csv"
)
TARGET = "default.payment.next.month"
# Never used as predictors, only to check how the model treats each group.
PERSONAL = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def load_raw(cache_dir: str | Path = "data") -> pd.DataFrame:
    path = Path(cache_dir) / "credit_card.csv"

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)

    raw = pd.read_csv(path, index_col="ID")

    if raw.isna().any().any() or not raw[TARGET].isin([0, 1]).all():
        raise ValueError("unexpected content in the downloaded data")

    return raw


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Behavioural features observed before the default month."""

    limit = raw["LIMIT_BAL"].astype(float)
    bills = raw[[f"BILL_AMT{i}" for i in range(1, 7)]].astype(float).to_numpy()
    payments = raw[[f"PAY_AMT{i}" for i in range(1, 7)]].astype(float).to_numpy()
    # Statuses -2, -1 and 0 mean no delay; 1 to 9 count the months of delay.
    delay = np.maximum(raw[STATUS].to_numpy(), 0)
    # The payment of month m settles the bill of month m - 1 (columns go back in time).
    due = np.maximum(bills[:, 1:], 0.0).sum(axis=1)
    paid = payments[:, :-1].sum(axis=1)
    ratio = np.where(due > 0, np.minimum(paid / np.where(due > 0, due, 1.0), 1.0), 1.0)

    return pd.DataFrame(
        {
            "limit": limit,
            "latest_delay": delay[:, 0],
            "worst_delay": delay.max(axis=1),
            "months_late": (delay > 0).sum(axis=1),
            "utilisation": bills[:, 0] / limit,
            "average_utilisation": bills.mean(axis=1) / limit,
            "payment_ratio": ratio,
            "last_payment_to_limit": payments[:, 0] / limit,
        },
        index=raw.index,
    )
