"""Fit on all of train_test.csv and write the two submission files.

    python predict.py
"""
from __future__ import annotations

import pandas as pd

from model import FreightModel

DATA = "data/"


def main() -> None:
    train = pd.read_csv(DATA + "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA + "validation.csv", parse_dates=["date"])
    model = FreightModel(trend="linear").fit(train)
    print(f"fitted on {len(train):,} rows; ignored {model.n_dropped_} corrupted labels; "
          f"in-sample noise {100 * model.resid_sd_:.1f}%")

    # 1) validation loads
    valid["predicted_rate"] = model.predict(valid).round(2)
    template = pd.read_csv(DATA + "validation_predictions_template.csv")
    out = template[["load_id"]].merge(valid[["load_id", "predicted_rate"]], on="load_id", how="left", validate="1:1")
    assert out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    out.to_csv("validation_predictions.csv", index=False)

    # 2) December chart: one fixed load, only the date changes. The file has no coordinates and
    #    no market_index, so take the city coordinates from the data and use each day's average
    #    market_index from the December rows of validation.csv (an input we are given).
    path = DATA + "december_chart_inputs.csv"
    dec = pd.read_csv(path)
    allrows = pd.concat([train, valid])
    pick = allrows.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    drop = allrows.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    feat = dec.join(pick, on="pickup").join(drop, on="delivery")
    feat["date"] = pd.to_datetime(feat["date"])
    daily_mi = valid.groupby("date")["market_index"].mean()
    dec["predicted_rate"] = model.predict(feat, daily_market_index=daily_mi).round(2)
    dec.to_csv(path, index=False)

    print(f"validation_predictions.csv: {len(out):,} rows, mean ${out.predicted_rate.mean():,.0f}")
    print(f"december chart: ${dec.predicted_rate.min():,.0f} to ${dec.predicted_rate.max():,.0f}")


if __name__ == "__main__":
    main()
