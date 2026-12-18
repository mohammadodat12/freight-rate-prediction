"""Back-test on train_test.csv the way the model will really be used: fit on the
past, predict the next two months. Also shows why a random split is misleading.

    python validate.py
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from model import FreightModel, OUTLIER_LOG_ERROR, fill_market_index, static_features

OUT = Path("reports")
FOLDS = [  # (last training month, test months) - each test block is 2 months, like Nov-Dec
    (4, (5, 6)), (5, (6, 7)), (6, (7, 8)), (7, (8, 9)), (8, (9, 10)),
]


class NaiveGBM:
    """What you get by feeding every column to a boosted model."""

    def __init__(self, quote_signal: bool):
        self.quote_signal = quote_signal

    def _X(self, df):
        X = static_features(df)
        X["market_index"] = df["market_index"]
        X["dow"], X["dom"], X["month"] = df["date"].dt.dayofweek, df["date"].dt.day, df["date"].dt.month
        if self.quote_signal:
            X["quote_signal"] = df["quote_signal"]
        return X

    def fit(self, df):
        self.m = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, objective="huber",
                                   alpha=0.1, random_state=0, verbose=-1)
        self.m.fit(self._X(df), np.log(df["posted_rate"] / df["distance"]))
        return self

    def predict(self, df):
        return np.exp(self.m.predict(self._X(df))) * df["distance"].to_numpy()


VARIANTS = {
    "naive GBM, all columns incl. quote_signal": lambda: NaiveGBM(True),
    "naive GBM, no quote_signal": lambda: NaiveGBM(False),
    "load effect only (no date, no market)": lambda: FreightModel(use_time=False),
    "decomposed, no trend": lambda: FreightModel(trend="none"),
    "decomposed, recent-level anchor": lambda: FreightModel(trend="recent"),
    "decomposed, linear trend": lambda: FreightModel(trend="linear"),
}


def metrics(actual, pred) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = np.abs(pred - actual)
    clean = np.abs(np.log(pred / actual)) < 0.5  # rows whose label is not one of the corrupted ones
    return {
        "n": int(len(actual)),
        "MAE": err.mean(), "MAPE%": 100 * (err / actual).mean(), "RMSE": np.sqrt((err ** 2).mean()),
        "MdAPE%": 100 * np.median(err / actual),
        "clean_MAE": err[clean].mean(), "clean_MAPE%": 100 * (err / actual)[clean].mean(),
        "clean_RMSE": np.sqrt((err[clean] ** 2).mean()),
        "bias%": 100 * np.mean(np.log(pred / actual)[clean]),
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv("data/train_test.csv", parse_dates=["date"])
    month = df["date"].dt.month
    rows, preds = [], {}

    for last, test_months in FOLDS:
        train, test = df[month <= last], df[month.isin(test_months)]
        for name, make in VARIANTS.items():
            p = make().fit(train).predict(test)
            rows.append({"split": f"train Jan-{last:02d} -> test {test_months[0]:02d}-{test_months[1]:02d}",
                         "model": name, **metrics(test["posted_rate"], p)})
            preds[(last, name)] = pd.Series(p, index=test.index)
        print(pd.DataFrame(rows[-len(VARIANTS):])[["split", "model", "MAE", "MAPE%", "clean_MAPE%", "bias%"]]
              .round(2).to_string(index=False), flush=True)

    # The trap: a shuffled split says quote_signal is great.
    for name in list(VARIANTS)[:2] + ["decomposed, linear trend"]:
        p = np.zeros(len(df))
        for a, b in KFold(5, shuffle=True, random_state=0).split(df):
            p[b] = VARIANTS[name]().fit(df.iloc[a]).predict(df.iloc[b])
        rows.append({"split": "random 5-fold (misleading)", "model": name, **metrics(df["posted_rate"], p)})

    # Unseen cities: validation has 8 cities that never appear in training.
    cities = np.array(sorted(set(df["pickup"])))
    rng = np.random.default_rng(0)
    for rep in range(3):
        held = set(rng.choice(cities, 8, replace=False))
        touches = (df["pickup"].isin(held) | df["delivery"].isin(held)).to_numpy()
        train, test = df[(month <= 8) & ~touches], df[month.isin((9, 10))]
        p = FreightModel(trend="linear").fit(train).predict(test)
        t = touches[test.index]
        rows.append({"split": f"8 cities hidden #{rep + 1}: rows on hidden cities", "model": "decomposed, linear trend",
                     **metrics(test["posted_rate"][t], p[t])})
        rows.append({"split": f"8 cities hidden #{rep + 1}: other rows", "model": "decomposed, linear trend",
                     **metrics(test["posted_rate"][~t], p[~t])})

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "validation_results.csv", index=False)
    summary = (res[res["split"].str.startswith("train")].groupby("model", sort=False)
               [["MAE", "MAPE%", "RMSE", "MdAPE%", "clean_MAE", "clean_MAPE%", "clean_RMSE", "bias%"]].mean())
    summary.to_csv(OUT / "validation_summary.csv")
    pd.set_option("display.width", 250)
    print("\nMean over the forward splits\n", summary.round(2).to_string())
    print("\n", res[~res["split"].str.startswith("train")][["split", "model", "n", "MAE", "MAPE%", "clean_MAE", "clean_MAPE%"]]
          .round(2).to_string(index=False))

    # Row-level errors of the chosen model on the last split, for the report charts.
    last, name = 8, "decomposed, linear trend"
    test = df.loc[preds[(last, name)].index].copy()
    test["pred"], test["pred_naive"] = preds[(last, name)], preds[(last, list(VARIANTS)[0])]
    test.to_csv(OUT / "backtest_sep_oct.csv", index=False)
    json.dump({"outlier_threshold": OUTLIER_LOG_ERROR}, open(OUT / "meta.json", "w"))


if __name__ == "__main__":
    main()
