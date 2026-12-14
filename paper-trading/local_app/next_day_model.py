"""Small, transparent nearest-session model for candidate next-session times."""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd


FEATURES = [
    "r1", "r5", "r20", "vol20", "range", "vol_ratio",
    "candle_body", "close_location",
]
ENTRY_SLOTS = [time(9, 15), time(9, 45), time(10, 15), time(10, 45), time(11, 15), time(11, 45), time(12, 15)]
EXIT_SLOTS = [time(10, 0), time(10, 30), time(11, 0), time(11, 30), time(12, 0), time(12, 30), time(13, 0), time(13, 25)]


def _session_dates(index) -> pd.Index:
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Taipei")
    return pd.Index(idx.date)


def make_features(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d.index = _session_dates(d.index)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    required = ["Open", "High", "Low", "Close", "Volume"]
    if any(column not in d.columns for column in required):
        return pd.DataFrame(columns=[*required, *FEATURES])
    for column in required:
        d[column] = pd.to_numeric(d[column], errors="coerce")
    # Remove impossible/corrupt bars, but retain genuine extreme market moves.
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=required)
    d = d[
        (d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
        & (d["Volume"] >= 0)
        & (d["High"] >= d[["Open", "Low", "Close"]].max(axis=1))
        & (d["Low"] <= d[["Open", "High", "Close"]].min(axis=1))
    ]
    if d.empty:
        return pd.DataFrame(columns=[*required, *FEATURES])
    close = d["Close"].astype(float)
    d["r1"] = close.pct_change(1)
    d["r5"] = close.pct_change(5)
    d["r20"] = close.pct_change(20)
    d["vol20"] = d["r1"].rolling(20).std()
    d["range"] = (d["High"].astype(float) - d["Low"].astype(float)) / close
    d["candle_body"] = (d["Close"].astype(float) - d["Open"].astype(float)) / close
    day_range = (d["High"].astype(float) - d["Low"].astype(float)).replace(0, np.nan)
    d["close_location"] = (d["Close"].astype(float) - d["Low"].astype(float)) / day_range
    vol_avg = d["Volume"].astype(float).rolling(20).mean()
    d["vol_ratio"] = d["Volume"].astype(float) / vol_avg.replace(0, np.nan)
    return d.dropna(subset=FEATURES)


def build_outcomes(intraday: pd.DataFrame) -> dict:
    if intraday.empty:
        return {}
    bars = intraday.copy()
    bars.index = pd.DatetimeIndex(pd.to_datetime(bars.index))
    if bars.index.tz is not None:
        bars.index = bars.index.tz_convert("Asia/Taipei")
    bars = bars.dropna(subset=["Close"]).sort_index()
    bars["session"] = _session_dates(bars.index)
    outcomes = {}

    for session, group in bars.groupby("session", sort=True):
        group = group.sort_index()
        if len(group) < 12:
            continue
        times = [stamp.time() for stamp in group.index]
        closes = group["Close"].astype(float).to_numpy()
        result = {}
        for entry in ENTRY_SLOTS:
            entry_ix = next((i for i, stamp in enumerate(times) if stamp >= entry), None)
            if entry_ix is None or closes[entry_ix] <= 0:
                continue
            entry_time = times[entry_ix].strftime("%H:%M")
            for exit_time in EXIT_SLOTS:
                if exit_time <= entry:
                    continue
                exit_ix = next((i for i, stamp in enumerate(times) if stamp >= exit_time), None)
                if exit_ix is None:
                    continue
                result[(entry_time, times[exit_ix].strftime("%H:%M"))] = closes[exit_ix] / closes[entry_ix] - 1
        if result:
            outcomes[session] = result
    return outcomes


def predict_pairs(daily: pd.DataFrame, intraday: pd.DataFrame, source_day, fee_pct: float, tax_pct: float, min_sessions: int = 20, min_win_rate: float = 55.0) -> tuple[pd.DataFrame, int]:
    features = make_features(daily)
    outcomes = build_outcomes(intraday)
    source_day = pd.Timestamp(source_day).date()
    if source_day not in features.index:
        eligible = [day for day in features.index if day <= source_day]
        if not eligible:
            return pd.DataFrame(), 0
        source_day = eligible[-1]

    feature_days = list(features.index)
    records = []
    for result_day, result in outcomes.items():
        if result_day <= source_day:
            previous_days = [day for day in feature_days if day < result_day]
            if not previous_days:
                continue
            previous_day = previous_days[-1]
            records.append({"features": features.loc[previous_day, FEATURES].astype(float).to_numpy(), "result": result})

    if len(records) < min_sessions:
        return pd.DataFrame(), len(records)

    matrix = np.vstack([record["features"] for record in records])
    target = features.loc[source_day, FEATURES].astype(float).to_numpy()
    scale = np.nanstd(matrix, axis=0)
    scale[scale == 0] = 1
    distance = np.sqrt(np.nanmean(((matrix - target) / scale) ** 2, axis=1))
    nearest = [records[i] for i in np.argsort(distance)[:min(20, len(records))]]
    pair_values = {}
    for record in nearest:
        for pair, value in record["result"].items():
            pair_values.setdefault(pair, []).append(float(value))

    total_cost = 2 * fee_pct / 100 + tax_pct / 100
    rows = []
    for (entry, exit_), values in pair_values.items():
        if len(values) < 8:
            continue
        net = np.asarray(values, dtype=float) - total_cost
        rows.append({
            "建議進場時間": entry,
            "建議出場時間": exit_,
            "相似交易日": len(values),
            "歷史勝率(%)": float((net > 0).mean() * 100),
            "平均淨報酬(%)": float(net.mean() * 100),
            "中位淨報酬(%)": float(np.median(net) * 100),
        })
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table[table["歷史勝率(%)"] >= min_win_rate].sort_values(
            ["平均淨報酬(%)", "歷史勝率(%)"], ascending=False
        )
    return table, len(records)


def predict_price_path(
    daily: pd.DataFrame,
    intraday: pd.DataFrame,
    source_day,
    min_sessions: int = 20,
    neighbors: int = 20,
) -> tuple[pd.DataFrame, int, int, dict]:
    """Estimate the next session's intraday price path from similar past sessions.

    Historical intraday closes are normalized to the preceding session's close.
    The returned path applies the median and interquartile range of the closest
    historical feature matches to the latest completed close.
    """
    features = make_features(daily)
    source_day = pd.Timestamp(source_day).date()
    if source_day not in features.index:
        eligible = [day for day in features.index if day <= source_day]
        if not eligible:
            return pd.DataFrame(), 0, 0, {}
        source_day = eligible[-1]

    if intraday.empty:
        return pd.DataFrame(), 0, 0, {}

    bars = intraday.copy()
    bars.index = pd.DatetimeIndex(pd.to_datetime(bars.index))
    if bars.index.tz is not None:
        bars.index = bars.index.tz_convert("Asia/Taipei")
    bars = bars.dropna(subset=["Close"]).sort_index()
    trading_clocks = bars.index.strftime("%H:%M")
    bars = bars[(trading_clocks >= "09:00") & (trading_clocks <= "13:30")]
    if "Volume" not in bars.columns:
        bars["Volume"] = 0.0
    bars["Volume"] = pd.to_numeric(bars["Volume"], errors="coerce").fillna(0).clip(lower=0)
    bars["session"] = _session_dates(bars.index)

    feature_days = list(features.index)
    records = []
    for result_day, group in bars.groupby("session", sort=True):
        if result_day > source_day or len(group) < 12:
            continue
        previous_days = [day for day in feature_days if day < result_day]
        if not previous_days:
            continue
        previous_day = previous_days[-1]
        previous_close = float(features.loc[previous_day, "Close"])
        if not np.isfinite(previous_close) or previous_close <= 0:
            continue

        group = group.sort_index()
        times = group.index.strftime("%H:%M")
        path = pd.Series(
            group["Close"].astype(float).to_numpy() / previous_close,
            index=times,
        )
        path = path[~path.index.duplicated(keep="last")]
        volume_path = pd.Series(group["Volume"].astype(float).to_numpy(), index=times)
        volume_path = volume_path[~volume_path.index.duplicated(keep="last")]
        # Yuanta labels its opening five-minute bar by its end (09:05).
        # Its Open represents the first traded price, before that bar's Close.
        if "09:00" not in path.index and "Open" in group.columns:
            opening = pd.to_numeric(group.loc[times == "09:05", "Open"], errors="coerce")
            if not opening.empty and np.isfinite(opening.iloc[0]) and opening.iloc[0] > 0:
                path.loc["09:00"] = float(opening.iloc[0]) / previous_close
                volume_path.loc["09:00"] = 0.0
        records.append({
            "features": features.loc[previous_day, FEATURES].astype(float).to_numpy(),
            "path": path,
            "volume_path": volume_path,
            "daily_volume": float(volume_path.sum()),
        })

    if len(records) < min_sessions:
        return pd.DataFrame(), len(records), 0, {}

    matrix = np.vstack([record["features"] for record in records])
    target = features.loc[source_day, FEATURES].astype(float).to_numpy()
    scale = np.nanstd(matrix, axis=0)
    scale[scale == 0] = 1
    distance = np.sqrt(np.nanmean(((matrix - target) / scale) ** 2, axis=1))
    nearest_records = [records[i] for i in np.argsort(distance)[:min(neighbors, len(records))]]
    path_matrix = pd.DataFrame([record["path"] for record in nearest_records])
    path_matrix = path_matrix.reindex(sorted(path_matrix.columns), axis=1)
    volume_matrix = pd.DataFrame([record["volume_path"] for record in nearest_records])
    volume_matrix = volume_matrix.reindex(columns=path_matrix.columns)

    latest_close = float(features.loc[source_day, "Close"])
    minimum_at_time = max(8, int(np.ceil(len(nearest_records) * 0.4)))
    rows = []
    for clock in path_matrix.columns:
        values = path_matrix[clock].dropna().astype(float).to_numpy()
        if len(values) < minimum_at_time:
            continue
        lower, median, upper = np.quantile(values, [0.25, 0.5, 0.75])
        volume_values = volume_matrix[clock].dropna().astype(float).to_numpy()
        if len(volume_values) < minimum_at_time:
            continue
        volume_lower, volume_median, volume_upper = np.quantile(
            volume_values, [0.25, 0.5, 0.75]
        )
        rows.append({
            "時間": clock,
            "預測價格": latest_close * median,
            "偏低估計": latest_close * lower,
            "偏高估計": latest_close * upper,
            "相對前收(%)": (median - 1) * 100,
            "該時刻樣本數": len(values),
            "預測區間成交量": volume_median,
            "偏低區間量": volume_lower,
            "偏高區間量": volume_upper,
        })

    if not rows:
        return pd.DataFrame(), len(records), len(nearest_records), {}
    table = pd.DataFrame(rows).set_index("時間")
    nearest_daily_volumes = np.asarray(
        [record["daily_volume"] for record in nearest_records], dtype=float
    )
    total_volume = {
        "low": float(np.quantile(nearest_daily_volumes, 0.25)),
        "median": float(np.median(nearest_daily_volumes)),
        "high": float(np.quantile(nearest_daily_volumes, 0.75)),
    }
    interval_median_sum = float(table["預測區間成交量"].sum())
    if interval_median_sum > 0:
        volume_scale = total_volume["median"] / interval_median_sum
        for column in ("預測區間成交量", "偏低區間量", "偏高區間量"):
            table[column] = table[column] * volume_scale
    table["預測累積成交量"] = table["預測區間成交量"].cumsum()
    table["預測偏低累積量"] = table["偏低區間量"].cumsum()
    table["預測偏高累積量"] = table["偏高區間量"].cumsum()
    return table, len(records), len(nearest_records), total_volume


def actual_session_path(intraday: pd.DataFrame, session_day) -> pd.DataFrame:
    """Return an actual session's price and cumulative volume by five-minute time."""
    if intraday.empty:
        return pd.DataFrame()
    bars = intraday.copy()
    bars.index = pd.DatetimeIndex(pd.to_datetime(bars.index))
    if bars.index.tz is not None:
        bars.index = bars.index.tz_convert("Asia/Taipei")
    if "Volume" not in bars.columns:
        bars["Volume"] = 0.0
    bars["Volume"] = pd.to_numeric(bars["Volume"], errors="coerce").fillna(0).clip(lower=0)
    bars["session"] = _session_dates(bars.index)
    session_day = pd.Timestamp(session_day).date()
    group = bars[bars["session"] == session_day].dropna(subset=["Close"]).sort_index()
    if group.empty:
        return pd.DataFrame()
    times = group.index.strftime("%H:%M")
    result = pd.DataFrame({
        "實際價格": group["Close"].astype(float).to_numpy(),
        "實際區間成交量": group["Volume"].astype(float).to_numpy(),
    }, index=times)
    result = result[~result.index.duplicated(keep="last")]
    result["實際累積成交量"] = result["實際區間成交量"].cumsum()
    return result


def walk_forward_backtest(
    daily: pd.DataFrame,
    intraday: pd.DataFrame,
    *,
    min_sessions: int = 20,
    neighbors: int = 20,
    max_test_sessions: int = 20,
) -> dict:
    """Evaluate forecasts chronologically, never using the target day's bars.

    Reports price-path errors against both actual prices and a flat previous-close
    baseline. The newest intraday date is deliberately excluded because it may
    still be an unfinished trading session.
    """
    empty = {
        "method": "依日期往前回測，不使用預測日資料",
        "sessions": 0,
        "points": 0,
        "mae": None,
        "baseline_mae": None,
        "mae_improvement_pct": None,
        "direction_accuracy_pct": None,
        "median_close_error": None,
        "coverage_iqr_pct": None,
        "from_date": None,
        "to_date": None,
    }
    if daily.empty or intraday.empty or max_test_sessions <= 0:
        return empty

    bars = intraday.copy()
    bars.index = pd.DatetimeIndex(pd.to_datetime(bars.index, errors="coerce"))
    bars = bars[~bars.index.isna()]
    if bars.index.tz is not None:
        bars.index = bars.index.tz_convert("Asia/Taipei").tz_localize(None)
    bars = bars.sort_index()
    session_days = sorted(set(bars.index.date))
    if len(session_days) < 2:
        return empty
    # Exclude the newest date unless it looks like a complete regular session.
    # This also lets a weekend backtest include Friday after the close.
    latest = session_days[-1]
    latest_bars = bars[bars.index.date == latest]
    latest_complete = (
        len(latest_bars) >= 50
        and latest_bars.index.min().strftime("%H:%M") <= "09:10"
        and latest_bars.index.max().strftime("%H:%M") >= "13:25"
    )
    eligible_targets = session_days if latest_complete else session_days[:-1]
    targets = eligible_targets[-max_test_sessions:]

    errors: list[float] = []
    baseline_errors: list[float] = []
    close_errors: list[float] = []
    directions: list[bool] = []
    covered: list[bool] = []
    tested_days: list[str] = []

    daily_index = pd.DatetimeIndex(pd.to_datetime(daily.index, errors="coerce"))
    clean_daily = daily.copy()
    clean_daily.index = daily_index
    clean_daily = clean_daily[~clean_daily.index.isna()].sort_index()

    for target_day in targets:
        prior_daily = clean_daily[
            pd.Index(pd.to_datetime(clean_daily.index).date) < target_day
        ]
        if prior_daily.empty:
            continue
        prior_bars = bars[bars.index.date < target_day]
        actual = actual_session_path(bars, target_day)
        if actual.empty:
            continue
        predicted, _, _, _ = predict_price_path(
            prior_daily,
            prior_bars,
            prior_daily.index[-1],
            min_sessions=min_sessions,
            neighbors=neighbors,
        )
        if predicted.empty:
            continue
        common = actual.index.intersection(predicted.index)
        if len(common) < 12:
            continue
        observed = actual.loc[common, "實際價格"].astype(float).to_numpy()
        forecast = predicted.loc[common, "預測價格"].astype(float).to_numpy()
        lower = predicted.loc[common, "偏低估計"].astype(float).to_numpy()
        upper = predicted.loc[common, "偏高估計"].astype(float).to_numpy()
        previous_close = float(prior_daily["Close"].iloc[-1])
        if previous_close <= 0 or not np.isfinite(previous_close):
            continue
        errors.extend(np.abs(forecast - observed).tolist())
        baseline_errors.extend(np.abs(previous_close - observed).tolist())
        close_errors.append(float(forecast[-1] - observed[-1]))
        directions.append(
            bool(np.sign(forecast[-1] - previous_close) == np.sign(observed[-1] - previous_close))
        )
        covered.extend(((observed >= lower) & (observed <= upper)).tolist())
        tested_days.append(target_day.isoformat())

    if not errors:
        return empty
    mae = float(np.mean(errors))
    baseline_mae = float(np.mean(baseline_errors))
    return {
        "method": "依日期往前回測，不使用預測日資料；與前收不變基準比較",
        "sessions": len(tested_days),
        "points": len(errors),
        "mae": mae,
        "baseline_mae": baseline_mae,
        "mae_improvement_pct": (
            float((baseline_mae - mae) / baseline_mae * 100)
            if baseline_mae > 0 else None
        ),
        "direction_accuracy_pct": float(np.mean(directions) * 100),
        "median_close_error": float(np.median(close_errors)),
        "coverage_iqr_pct": float(np.mean(covered) * 100),
        "from_date": tested_days[0],
        "to_date": tested_days[-1],
    }
