import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
from pathlib import Path
from datetime import datetime, time

# Next-session research prototype. Signals are statistical estimates, not guarantees.
st.set_page_config(page_title="00403A 隔日訊號研究版", page_icon="📈", layout="wide")

st.sidebar.header("設定")
ticker = st.sidebar.text_input("Yahoo Finance 代號", "00403A.TW")
stock_name = st.sidebar.text_input("標的名稱", "主動統一升級50")
shares = st.sidebar.number_input("持有股數（損益估算）", min_value=0, value=0, step=100)
buy_price = st.sidebar.number_input("平均買進價格（元）", min_value=0.0, value=0.0, step=0.01)
fee_pct = st.sidebar.number_input("單邊手續費率（%）", min_value=0.0, value=0.1425, step=0.01)
tax_pct = st.sidebar.number_input("賣出交易稅率（%）", min_value=0.0, value=0.1, step=0.01)
min_days = st.sidebar.number_input("啟用訊號所需歷史交易日", min_value=10, value=30, step=5)
min_win = st.sidebar.slider("最低歷史勝率（%）", min_value=50, max_value=80, value=55)
refresh = st.sidebar.checkbox("每分鐘更新畫面", value=True)
if refresh:
    st_autorefresh(interval=60_000, key="refresh")

st.title(f"📈 {ticker} 隔日盤中訊號研究版")
st.caption("收盤後以相似歷史行情估計下一交易日的進出場時段；盤中資料會保存到本機，供後續回測。")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
SAFE_TICKER = ticker.replace("/", "_").replace("\\", "_")
INTRA_FILE = DATA_DIR / f"{SAFE_TICKER}_5m.csv"

@st.cache_data(ttl=50)
def fetch_data(symbol):
    obj = yf.Ticker(symbol)
    daily = obj.history(period="2y", interval="1d", auto_adjust=False)
    intraday = obj.history(period="5d", interval="5m", auto_adjust=False)
    return daily, intraday

def append_intraday(intraday, path):
    if intraday.empty:
        return pd.DataFrame()
    fresh = intraday.copy()
    fresh.index = pd.to_datetime(fresh.index, utc=True).tz_convert("Asia/Taipei")
    fresh = fresh[~fresh.index.duplicated(keep="last")]
    if path.exists():
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        old.index = pd.to_datetime(old.index, utc=True).tz_convert("Asia/Taipei")
        merged = pd.concat([old, fresh]).sort_index()
        merged = merged[~merged.index.duplicated(keep="last")]
    else:
        merged = fresh
    merged.to_csv(path)
    return merged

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
        day_map = {}
        for en in entry_slots:
            ei = np.flatnonzero(np.array([v.time() >= en for v in ts]))
            if not len(ei):
                continue
            ep = float(group["Close"].iloc[ei[0]])
            et = ts[ei[0]].strftime("%H:%M")
            for ex in exit_slots:
                if ex <= en:
                    continue
                xi = np.flatnonzero(np.array([v.time() >= ex for v in ts]))
                if not len(xi):
                    continue
                xp = float(group["Close"].iloc[xi[0]])
                xt = ts[xi[0]].strftime("%H:%M")
                day_map[(et, xt)] = xp / ep - 1
        if day_map:
            outcomes[day] = day_map
    return outcomes

def predict_pairs(features, outcomes, threshold):
    # Pair previous-session features with the following session's realized intraday returns.
    days = list(outcomes.keys())
    if len(days) < 2:
        return pd.DataFrame(), 0
    feat = features.copy()
    feat.index = pd.to_datetime(feat.index).date
    cols = ["r1", "r5", "r20", "vol20", "range", "vol_ratio"]
    rows = []
    for i in range(1, len(days)):
        prev_day, result_day = days[i - 1], days[i]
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
    # Standardized distance to the 20 most similar completed prior sessions.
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

try:
    daily, recent_intra = fetch_data(ticker)
    if daily.empty:
        st.error("抓不到日線資料，請確認代號或稍後再試。")
        st.stop()
    intra = append_intraday(recent_intra, INTRA_FILE)
    features = make_features(daily)
    outcomes = build_outcomes(intra)
    table, completed_samples = predict_pairs(features, outcomes, min_win)

    latest = daily.iloc[-1]
    prev_close = float(daily["Close"].iloc[-2]) if len(daily) > 1 else float(latest["Close"])
    current = float(intra["Close"].dropna().iloc[-1]) if not intra.empty else float(latest["Close"])
    st.subheader("目前行情")
    c1, c2, c3 = st.columns(3)
    c1.metric("最新價格", f"{current:.2f} 元", f"{(current / prev_close - 1) * 100:+.2f}%")
    c2.metric("資料累積交易日", f"{len(outcomes)} 天")
    c3.metric("個人持倉估算", f"{((current-buy_price)*shares):+,.0f} 元" if buy_price > 0 else "未設定成本")

    st.subheader("下一交易日候選時段")
    if len(outcomes) < min_days or completed_samples < min_days:
        st.warning(f"資料尚不足：目前累積 {len(outcomes)} 個盤中交易日、{completed_samples} 筆可配對樣本；設定門檻為 {min_days}。程式會持續保存資料，累積足夠後才顯示候選訊號。請讓 Streamlit 在交易時段保持執行。")
    elif table.empty:
        st.info("目前沒有符合最低勝率門檻的時段組合。")
    else:
        st.caption(f"使用最近最多 20 個相似歷史樣本；成本估算含單邊手續費與賣出交易稅。樣本數不代表獲利保證。")
        st.dataframe(table.head(10).round(2), use_container_width=True, hide_index=True)
        best = table.iloc[0]
        st.success(f"候選提醒：下一交易日約 {best['預估進場']} 觀察進場，約 {best['預估出場']} 觀察出場；相似樣本勝率 {best['歷史勝率']:.1f}%，平均淨報酬 {best['平均淨報酬(%)']:+.2f}%。這是歷史相似日估計，不是保證買賣建議。")
        # Fire a one-time in-app toast when a suggested time window arrives.
        if not intra.empty:
            latest_bar_time = pd.Timestamp(intra.index[-1])
            wall_time = datetime.now().time()
            live_today = latest_bar_time.date() == datetime.now().date() and abs((datetime.now() - latest_bar_time.replace(tzinfo=None)).total_seconds()) < 15 * 60
            if live_today:
                current_hm = wall_time.strftime("%H:%M")
                for label, suggested in (("進場觀察", best["預估進場"]), ("出場觀察", best["預估出場"])):
                    if current_hm == suggested:
                        alert_key = f"{ticker}_{latest_bar_time.date()}_{label}_{suggested}"
                        if st.session_state.get("last_time_alert") != alert_key:
                            st.toast(f"{label}時段：{suggested}（模型候選時段）", icon="🔔")
                            st.session_state["last_time_alert"] = alert_key

    st.subheader("歷史價格與均線")
    chart = daily.tail(90).copy()
    chart["MA5"] = chart["Close"].rolling(5).mean()
    chart["MA20"] = chart["Close"].rolling(20).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=chart.index, y=chart["Close"], name="收盤價"))
    fig.add_trace(go.Scatter(x=chart.index, y=chart["MA5"], name="MA5"))
    fig.add_trace(go.Scatter(x=chart.index, y=chart["MA20"], name="MA20"))
    fig.update_layout(height=420, xaxis_title="日期", yaxis_title="價格（元）")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"資料最後更新：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}｜盤中資料檔：{INTRA_FILE}")
    st.caption("提醒：本研究版不會自動下單；Yahoo Finance 資料可能延遲、缺漏或修正。歷史統計不保證未來表現。")
except Exception as e:
    st.error("讀取或分析資料時發生問題。")
    st.caption(f"錯誤訊息：{e}")
