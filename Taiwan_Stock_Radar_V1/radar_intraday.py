import json
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

ROOT = Path(__file__).resolve().parent
TAIPEI = ZoneInfo("Asia/Taipei")


def make_features(daily):
    d = daily.copy()
    c = d["Close"].astype(float)
    d["r1"] = c.pct_change(1)
    d["r5"] = c.pct_change(5)
    d["r20"] = c.pct_change(20)
    d["vol20"] = d["r1"].rolling(20).std()
    d["range"] = (d["High"] - d["Low"]) / c
    d["vol_ratio"] = d["Volume"] / d["Volume"].rolling(20).mean()
    return d.dropna(subset=["r1", "r5", "r20", "vol20", "range", "vol_ratio"])

def local_day(index):
    return pd.Index(pd.to_datetime(index).date)

def build_outcomes(intra):
    """For each session, calculate gross return for fixed 5-minute entry/exit slots."""
    if intra.empty:
        return {}
    x = intra.dropna(subset=["Close"]).copy()
    x["session"] = local_day(x.index)
    outcomes = {}
    # Entry times every 30 minutes; exit at later slots, including near close.
    entry_slots = [time(9, 15), time(9, 45), time(10, 15), time(10, 45), time(11, 15), time(11, 45), time(12, 15)]
    exit_slots = [time(10, 0), time(10, 30), time(11, 0), time(11, 30), time(12, 0), time(12, 30), time(13, 0), time(13, 25)]
    for day, group in x.groupby("session"):
        group = group.sort_index()
        if len(group) < 12:
            continue
        ts = pd.DatetimeIndex(group.index)
        if ts[-1].time() < exit_slots[-1]:
            continue
        day_map = {}
        for en in entry_slots:
            ei = np.flatnonzero(ts.time == en)
            if not len(ei):
                continue
            ep = float(group["Close"].iloc[ei[0]])
            et = ts[ei[0]].strftime("%H:%M")
            for ex in exit_slots:
                if ex <= en:
                    continue
                xi = np.flatnonzero(ts.time == ex)
                if not len(xi):
                    continue
                xp = float(group["Close"].iloc[xi[0]])
                xt = ts[xi[0]].strftime("%H:%M")
                day_map[(et, xt)] = xp / ep - 1
        if day_map:
            outcomes[day] = day_map
    return outcomes

def predict_pairs(features, outcomes, previous_session, threshold, min_days, fee_pct, tax_pct):
    # Pair previous-session features with the following session's realized intraday returns.
    days = list(outcomes.keys())
    if len(days) < 2:
        return pd.DataFrame(), 0
    feat = features.copy()
    feat.index = pd.to_datetime(feat.index).date
    cols = ["r1", "r5", "r20", "vol20", "range", "vol_ratio"]
    rows = []
    for result_day in days:
        prev_day = previous_session.get(result_day)
        if prev_day not in feat.index:
            continue
        row = feat.loc[prev_day]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        record = {c: float(row[c]) for c in cols}
        record["result"] = outcomes[result_day]
        rows.append(record)
    if not rows:
        return pd.DataFrame(), 0
    latest_day = feat.index[-1]
    latest = feat.loc[latest_day]
    if isinstance(latest, pd.DataFrame):
        latest = latest.iloc[-1]
    # Compare with up to 20 similar sessions whose outcomes are already known.
    matrix = np.array([[r[c] for c in cols] for r in rows], dtype=float)
    target = np.array([float(latest[c]) for c in cols])
    scale = np.nanstd(matrix, axis=0)
    scale[scale == 0] = 1
    dist = np.sqrt(np.nanmean(((matrix - target) / scale) ** 2, axis=1))
    nearest_idx = np.argsort(dist)[:min(20, len(rows))]
    neighbors = [rows[i] for i in nearest_idx]
    counts = {}
    for r in neighbors:
        for pair, ret in r["result"].items():
            counts.setdefault(pair, []).append(ret)
    out = []
    costs = 2 * fee_pct / 100 + tax_pct / 100
    for pair, vals in counts.items():
        if len(vals) < max(8, min_days // 2):
            continue
        net = np.array(vals) - costs
        win = float((net > 0).mean())
        out.append({"預估進場": pair[0], "預估出場": pair[1], "相似樣本": len(vals),
                    "歷史勝率": win * 100, "平均淨報酬(%)": float(net.mean() * 100),
                    "中位淨報酬(%)": float(np.median(net) * 100)})
    table = pd.DataFrame(out)
    if not table.empty:
        table = table[table["歷史勝率"] >= threshold].sort_values(["平均淨報酬(%)", "歷史勝率"], ascending=False)
    return table, len(rows)


def load_radar():
    raw = (ROOT / "docs" / "data.js").read_text(encoding="utf-8").strip()
    prefix = "window.MARKET_DATA = "
    if not raw.startswith(prefix) or not raw.endswith(";"):
        raise ValueError("雷達資料格式錯誤。")
    radar = json.loads(raw[len(prefix):-1])
    if radar["mode"] == "demo":
        raise ValueError("請先產生使用真實行情的雷達資料。")
    cutoff = datetime.strptime(radar["asof"], "%Y-%m-%d").date()
    stocks = [
        {**stock, "group": group["group"]}
        for group in radar["ranks"]
        for stock in group["stocks"]
        if stock["pred"] > 0
    ]
    return cutoff, radar["sourceLabel"], sorted(stocks, key=lambda stock: (-stock["pred"], stock["symbol"]))


@st.cache_data(ttl=300)
def load_history(symbol):
    ticker = yf.Ticker(symbol)
    daily = ticker.history(period="2y", interval="1d", auto_adjust=False, raise_errors=True)
    # Keep previously downloaded bars as Yahoo's rolling history window advances.
    path = ROOT / "intraday_cache" / f"{symbol}_5m.csv"
    previous = pd.DataFrame()
    if path.exists():
        previous = pd.read_csv(path, index_col=0)
        previous.index = pd.to_datetime(previous.index, utc=True).tz_convert(TAIPEI)
    try:
        recent = ticker.history(period="60d", interval="5m", auto_adjust=False, raise_errors=True)
    except Exception:
        if previous.empty:
            raise
        return daily, previous, True
    if recent.empty:
        return daily, previous, True
    recent = recent[["Close"]].dropna()
    recent.index = pd.to_datetime(recent.index, utc=True).tz_convert(TAIPEI)
    bars = pd.concat([previous, recent])
    bars = bars[~bars.index.duplicated(keep="last")].sort_index()
    path.parent.mkdir(exist_ok=True)
    bars.to_csv(path)
    return daily, bars, False


def estimate_windows(daily, bars, cutoff, threshold, min_days, fee_pct, tax_pct):
    if daily.empty or bars.empty:
        return pd.DataFrame(), 0
    daily = daily.sort_index()
    sessions = daily.index.date
    daily = daily.loc[sessions <= cutoff]
    features = make_features(daily)
    if features.empty or features.index[-1].date() != cutoff:
        raise ValueError("缺少雷達基準日的完整日線特徵。")
    sessions = daily.index.date
    previous_session = dict(zip(sessions[1:], sessions[:-1]))
    bars = bars.loc[bars.index.date <= cutoff]
    outcomes = build_outcomes(bars)
    return predict_pairs(features, outcomes, previous_session, threshold, min_days, fee_pct, tax_pct)


def main():
    st.set_page_config(page_title="股票雷達｜隔日盤中時段", layout="wide")
    st.title("股票雷達｜隔日盤中時段")
    try:
        cutoff, source, stocks = load_radar()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"無法讀取股票雷達資料：{error}")
        return

    st.caption(f"雷達基準日 {cutoff} · {source} · 時段以台北時間顯示")
    st.caption("時段對應雷達基準日的下一個交易日。更新雷達資料後才會換到新的預測基準日。")
    if not stocks:
        st.info("這期雷達沒有預估報酬為正的股票。")
        return
    limit = st.sidebar.number_input("最多分析幾檔", min_value=1, max_value=10, value=3)
    threshold = st.sidebar.slider("最低歷史勝率（%）", 50, 80, 55)
    min_days = st.sidebar.number_input("最少配對交易日", min_value=10, value=30)
    fee_pct = st.sidebar.number_input("單邊手續費率（%）", min_value=0.0, value=0.1425, format="%.4f")
    tax_pct = st.sidebar.number_input("賣出交易稅率（%）", min_value=0.0, value=0.3, format="%.4f")

    for stock in stocks[:limit]:
        symbol = stock["symbol"]
        suffix = {"TWSE": ".TW", "TPEX": ".TWO"}.get(stock["market"].upper())
        st.subheader(f"{symbol} {stock['name']}")
        st.caption(f"{stock['group']} · 雷達預估開盤至收盤報酬 {stock['pred']:+.4f}%")
        if suffix is None or not symbol.isascii() or not symbol.isalnum():
            st.warning("找不到對應的 Yahoo Finance 股票代號。")
            continue
        try:
            daily, bars, cached_only = load_history(symbol + suffix)
            table, samples = estimate_windows(daily, bars, cutoff, threshold, min_days, fee_pct, tax_pct)
        except Exception as error:
            st.warning(f"目前無法產生時段：{error}")
            continue
        if cached_only:
            st.caption("本次使用已保存的 5 分鐘行情。")
        if samples < min_days:
            st.info(f"可配對交易日 {samples} 天，門檻為 {min_days} 天。")
        elif table.empty:
            st.info("沒有時段達到最低歷史勝率或時段樣本數門檻。")
        else:
            st.dataframe(table.head(10).round(2), hide_index=True)


if __name__ == "__main__":
    main()
