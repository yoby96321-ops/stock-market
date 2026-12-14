"""Chronological Ridge forecasts and portfolio replay for the two local entry points."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from next_day_model import FEATURES, make_features

FIXED_ALPHA = 10.0
ALPHAS = (FIXED_ALPHA, 0.1, 1.0, 100.0)
MIN_TRAIN = 30
MIN_VALIDATION = 15
VALIDATION_WINDOW = 20


@dataclass
class Portfolio:
    shares: int
    cash: float = 0.0

    def execute(self, forecast, opening, fee, tax, slip):
        if forecast is None:
            return "維持持倉", 0
        threshold = 2 * fee + tax + 2 * slip
        if self.shares and forecast < -threshold:
            quantity = self.shares
            self.cash += quantity * opening * (1 - slip) * (1 - fee - tax)
            self.shares = 0
            return "賣出", quantity
        if not self.shares and forecast > threshold:
            unit_cost = opening * (1 + slip) * (1 + fee)
            quantity = int(self.cash / unit_cost)
            if quantity:
                self.cash -= quantity * unit_cost
                self.shares = quantity
                return "買回", quantity
        return "維持持倉" if self.shares else "保留現金", 0

    def value(self, close):
        return self.cash + self.shares * close


def compare_ridge_portfolios(
    daily: pd.DataFrame, shares=5000, fee_pct=0.14, tax_pct=0.1, slippage_pct=0.05,
) -> tuple[pd.DataFrame, dict]:
    """Fit after each close, tune on already realized returns, trade next open."""
    daily = daily.sort_index().copy()
    daily.index = pd.DatetimeIndex(daily.index)
    if daily.index.tz is not None:
        daily.index = daily.index.tz_convert("Asia/Taipei").tz_localize(None)
    daily.index = pd.Index(daily.index.date)
    daily = daily.loc[~daily.index.duplicated(keep="last")]
    cols = ["Open", "High", "Low", "Close", "Volume"]
    daily = daily[cols].apply(pd.to_numeric, errors="coerce")
    daily = daily.replace([np.inf, -np.inf], np.nan).dropna()
    daily = daily.loc[
        (daily[cols[:4]] > 0).all(axis=1)
        & (daily["Volume"] >= 0)
        & (daily["High"] >= daily[["Open", "Low", "Close"]].max(axis=1))
        & (daily["Low"] <= daily[["Open", "High", "Close"]].min(axis=1))
    ]
    features = make_features(daily)
    # Shift the raw trading-day sequence first, so features dropped for missing
    # values cannot turn tomorrow's label into a later day's return.
    returns = daily["Close"].shift(-1) / daily["Close"] - 1
    fee, tax, slip = fee_pct / 100, tax_pct / 100, slippage_pct / 100
    fixed_candidates = {alpha: Portfolio(shares) for alpha in ALPHAS}
    adaptive = Portfolio(shares)
    daily_growth = {alpha: [] for alpha in ALPHAS}
    previous_values: dict[float, float] = {}
    pending: dict[float, float] = {}
    selected = FIXED_ALPHA
    next_signal = {}
    rows = []
    actual_returns = daily["Close"].pct_change()
    previous_returns = actual_returns.shift(1)
    for day, bar in daily.iterrows():
        close = float(bar["Close"])
        opening = float(bar["Open"])
        prediction = pending.get(selected)
        fixed_prediction = pending.get(FIXED_ALPHA)
        action, quantity = adaptive.execute(prediction, opening, fee, tax, slip)
        fixed_action, _ = fixed_candidates[FIXED_ALPHA].execute(
            fixed_prediction, opening, fee, tax, slip
        )
        for alpha, portfolio in fixed_candidates.items():
            if alpha != FIXED_ALPHA:
                portfolio.execute(pending.get(alpha), opening, fee, tax, slip)
            value = portfolio.value(close)
            if pending and previous_values.get(alpha, 0) > 0:
                daily_growth[alpha].append(value / previous_values[alpha])
            previous_values[alpha] = value
        rows.append({
            "日期": day.isoformat(),
            "Ridge調參模型α": selected if prediction is not None else np.nan,
            "Ridge調參預測(%)": np.nan if prediction is None else prediction * 100,
            "Ridge調參決策": action,
            "Ridge調參成交股數": quantity,
            "Ridge調參資產(元)": round(adaptive.value(close), 2),
            "Ridge固定預測(%)": np.nan if fixed_prediction is None else fixed_prediction * 100,
            "Ridge固定決策": fixed_action,
            "Ridge固定資產(元)": round(previous_values[FIXED_ALPHA], 2),
            "一直持有資產(元)": round(shares * close, 2),
            "實際日報酬(%)": actual_returns.loc[day] * 100,
            "前日報酬基準(%)": previous_returns.loc[day] * 100,
        })

        pending = {}
        next_signal = {}
        if day not in features.index:
            continue
        # Labels through yesterday's feature row are known at today's close.
        train = features.loc[features.index < day, FEATURES]
        target = returns.reindex(train.index)
        valid = np.isfinite(target)
        train, target = train.loc[valid], target.loc[valid]
        if len(train) < MIN_TRAIN:
            continue

        x = train.to_numpy(dtype=float)
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale < 1e-12] = 1.0
        design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
        current = np.r_[1.0, (features.loc[day, FEATURES].to_numpy(dtype=float) - mean) / scale]
        gram = design.T @ design
        rhs = design.T @ target.to_numpy(dtype=float)
        penalty = np.diag([0.0] + [1.0] * len(FEATURES))
        pending = {
            alpha: float(current @ np.linalg.solve(gram + alpha * penalty, rhs))
            for alpha in ALPHAS
        }
        selected = FIXED_ALPHA
        if len(daily_growth[FIXED_ALPHA]) >= MIN_VALIDATION:
            scores = {
                alpha: np.prod(daily_growth[alpha][-VALIDATION_WINDOW:])
                for alpha in ALPHAS
            }
            # Fixed alpha comes first and wins ties.
            selected = max(ALPHAS, key=scores.__getitem__)
        next_signal = {
            "as_of": day.isoformat(), "alpha": selected,
            "prediction_pct": pending[selected] * 100, "train_days": len(train),
            "validation_days": min(VALIDATION_WINDOW, len(daily_growth[FIXED_ALPHA])),
        }
    return pd.DataFrame(rows), next_signal
