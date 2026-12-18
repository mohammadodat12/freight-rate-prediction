"""Freight rate model.

log(rate / distance) = market level(date, market_index) + load effect(lane, equipment, weight)

* The market level is a small linear model so it can be extrapolated past the
  training dates: trend + market_index + weekday + quarter-end ramp.
* The load effect is a gradient-boosted model on features that do not depend on
  the date, so it is the same in any month.
* quote_signal is deliberately not used (see README: it is the target in some
  months, inverted in others and pure noise in the period we must predict).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

EQUIPMENT = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
ORIGIN = pd.Timestamp("2025-01-01")
OUTLIER_LOG_ERROR = 0.30  # corrupted labels are off by x0.2-0.4 or x2.3-5; clean noise is ~2%
STATIC = ["distance", "equipment", "weight", "weight_negative", "pickup_lat", "pickup_lon",
          "delivery_lat", "delivery_lon", "air_miles", "circuity"]


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3959 * 2 * np.arcsin(np.sqrt(h))


def static_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"].astype(float)
    X["equipment"] = df["equipment"].map(EQUIPMENT).astype(float)
    X["weight"] = df["weight"].abs()  # negative weights are sign errors; missing stays NaN
    X["weight_negative"] = (df["weight"] < 0).astype(int)
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        X[col] = df[col]
    X["air_miles"] = haversine(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    X["circuity"] = X["distance"] / X["air_miles"]
    return X[STATIC]


def fill_market_index(df: pd.DataFrame, daily: pd.Series | None = None) -> pd.Series:
    """Row market_index; where missing use that day's mean (from `daily` or the frame itself)."""
    if daily is None:
        daily = df.groupby("date")["market_index"].mean()
    day_mean = df["date"].map(daily)
    row = df["market_index"] if "market_index" in df else pd.Series(np.nan, index=df.index)
    return row.fillna(day_mean).fillna(daily.mean())


def level_features(date: pd.Series, market_index: pd.Series, trend: str,
                   equipment: pd.Series | None = None) -> np.ndarray:
    """Columns of the market-level regression. `equipment` adds a separate quarter-end ramp
    for Flatbed and Reefer (Flatbed ramps about three times as hard as Dry Van)."""
    dow = date.dt.dayofweek.to_numpy()
    in_quarter_end_month = date.dt.month.isin([3, 6, 9, 12]).to_numpy()
    progress = np.where(in_quarter_end_month, date.dt.day / date.dt.days_in_month, 0.0)
    cols = [np.ones(len(date)), market_index.to_numpy(), progress, progress ** 2]
    cols += [(dow == d).astype(float) for d in range(1, 7)]
    if trend == "linear":
        cols.append((date - ORIGIN).dt.days.to_numpy() / 365.0)
    if equipment is not None:
        for name in ("Flatbed", "Reefer"):
            is_eq = (equipment == name).to_numpy().astype(float)
            cols += [progress * is_eq, progress ** 2 * is_eq]
    return np.column_stack(cols)


class FreightModel:
    def __init__(self, trend: str = "linear", recent_days: int = 45, n_estimators: int = 700,
                 use_time: bool = True, equipment_ramp: bool = True, seed: int = 0):
        self.trend, self.recent_days, self.use_time, self.seed = trend, recent_days, use_time, seed
        self.equipment_ramp = equipment_ramp
        self.gbm_params = dict(n_estimators=n_estimators, learning_rate=0.03, num_leaves=31,
                               min_child_samples=40, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=seed, verbose=-1)

    def _level(self, df, mi):
        if not self.use_time:
            return np.zeros(len(df))
        return self._L(df, mi) @ self.coef_ + self.shift_

    def _L(self, df, mi):
        return level_features(df["date"], mi, self.trend, df["equipment"] if self.equipment_ramp else None)

    def fit(self, df: pd.DataFrame) -> "FreightModel":
        df = df.reset_index(drop=True)
        y = np.log(df["posted_rate"] / df["distance"]).to_numpy()
        X, mi = static_features(df), fill_market_index(df)
        L = self._L(df, mi)
        keep = np.ones(len(df), bool)
        level = np.zeros(len(df))
        self.coef_, self.shift_ = np.zeros(L.shape[1]), 0.0
        for _ in range(3):  # backfit: load effect <-> market level, dropping corrupted labels
            self.gbm_ = lgb.LGBMRegressor(**self.gbm_params).fit(X[keep], (y - level)[keep])
            load = self.gbm_.predict(X)
            if self.use_time:
                self.coef_ = np.linalg.lstsq(L[keep], (y - load)[keep], rcond=None)[0]
                level = L @ self.coef_
            keep = np.abs(y - load - level) < OUTLIER_LOG_ERROR
        if self.use_time and self.trend == "recent":  # no slope: anchor on the latest level
            recent = keep & (df["date"] > df["date"].max() - pd.Timedelta(days=self.recent_days)).to_numpy()
            self.shift_ = float(np.mean((y - load - level)[recent]))
        self.n_dropped_ = int((~keep).sum())
        self.resid_sd_ = float(np.std((y - load - level - self.shift_)[keep]))
        return self

    def predict(self, df: pd.DataFrame, daily_market_index: pd.Series | None = None) -> np.ndarray:
        mi = fill_market_index(df, daily_market_index)
        log_rpm = self.gbm_.predict(static_features(df)) + self._level(df, mi)
        return np.exp(log_rpm) * df["distance"].to_numpy()
