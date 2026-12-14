
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
from datetime import datetime
import platform

# ==========================================
# 1. 基本設定
# ==========================================

st.set_page_config(
    page_title="00403A 股票監控系統",
    page_icon="📈",
    layout="wide"
)

STOCK_CODE = "00403A.TW"
STOCK_NAME = "主動統一升級50"

# 每60秒更新一次畫面
st_autorefresh(interval=60 * 1000, key="stock_refresh")

st.title("📈 00403A 股票趨勢監控系統")
st.caption("自動觀察股價、分析趨勢，並在出現風險或轉強訊號時提醒你。")

# ==========================================
# 2. 側邊設定
# ==========================================

st.sidebar.header("⚙️ 我的股票設定")

buy_price = st.sidebar.number_input(
    "我的平均買進價格（元）",
    min_value=0.0,
    value=0.0,
    step=0.01,
    help="如果還沒買進，先填0即可。"
)

shares = st.sidebar.number_input(
    "我持有幾股",
    min_value=0,
    value=0,
    step=100
)

yellow_loss = st.sidebar.number_input(
    "開始注意的虧損比例（%）",
    min_value=0.1,
    value=3.0,
    step=0.5
)

red_loss = st.sidebar.number_input(
    "嚴重虧損提醒比例（%）",
    min_value=0.1,
    value=5.0,
    step=0.5
)

if red_loss <= yellow_loss:
    st.sidebar.error("嚴重虧損比例必須大於一般提醒比例。")

st.sidebar.divider()

st.sidebar.write("🔄 更新頻率：每60秒")
st.sidebar.write("📊 分析標的：00403A")
st.sidebar.write("📡 資料來源：Yahoo Finance")

# ==========================================
# 3. 抓取股票資料
# ==========================================

@st.cache_data(ttl=50)
def get_stock_data():

    # 抓取近一年的每日股價
    daily = yf.Ticker(STOCK_CODE).history(
        period="1y",
        interval="1d",
        auto_adjust=False
    )

    # 抓取近5天的盤中股價
    intraday = yf.Ticker(STOCK_CODE).history(
        period="5d",
        interval="5m",
        auto_adjust=False
    )

    return daily, intraday


try:
    daily, intraday = get_stock_data()

    if daily.empty:
        st.error("目前抓不到股票資料，請稍後再試。")
        st.stop()

    daily = daily.dropna(subset=["Close"]).copy()

    # ======================================
    # 4. 計算股票分析指標
    # ======================================

    close = daily["Close"]

    # MA5：最近5個交易日的平均價格
    daily["MA5"] = close.rolling(5).mean()

    # MA20：最近20個交易日的平均價格
    daily["MA20"] = close.rolling(20).mean()

    # RSI：觀察最近股價強弱
    change = close.diff()

    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    daily["RSI"] = 100 - (100 / (1 + rs))

    daily.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    daily.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "RSI"
    ] = 50

    # MACD：觀察股價上漲或下跌的動能
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    daily["MACD"] = ema12 - ema26

    daily["MACD_Signal"] = daily["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    # 成交量平均值
    daily["Volume_MA5"] = daily["Volume"].rolling(5).mean()

    latest = daily.iloc[-1]
    previous = daily.iloc[-2]

    # ======================================
    # 5. 取得最新股價
    # ======================================

    if not intraday.empty:
        current_price = float(intraday["Close"].dropna().iloc[-1])
        price_time = intraday.index[-1]
        price_source = "盤中5分鐘資料"
    else:
        current_price = float(latest["Close"])
        price_time = daily.index[-1]
        price_source = "最近一個交易日收盤資料"

    previous_close = float(previous["Close"])

    change_percent = (
        (current_price - previous_close)
        / previous_close * 100
    )

    # ======================================
    # 6. 計算個人損益
    # ======================================

    if buy_price > 0:

        profit_percent = (
            (current_price - buy_price)
            / buy_price * 100
        )

        profit_money = (
            (current_price - buy_price) * shares
        )

    else:
        profit_percent = None
        profit_money = None

    # ======================================
    # 7. 判斷上漲與下跌訊號
    # ======================================

    bullish = []
    bearish = []

    # 均線方向
    if latest["MA5"] > latest["MA20"]:
        bullish.append("短期平均價格高於中期平均價格，走勢偏強。")
    elif latest["MA5"] < latest["MA20"]:
        bearish.append("短期平均價格低於中期平均價格，走勢偏弱。")

    # MACD方向
    if latest["MACD"] > latest["MACD_Signal"]:
        bullish.append("上漲動能目前比較強。")
    else:
        bearish.append("上漲動能不足，股價可能還在整理。")

    # RSI方向
    if latest["RSI"] > 50 and latest["RSI"] > previous["RSI"]:
        bullish.append("買方力量正在增加，RSI也正在上升。")
    elif latest["RSI"] < 40:
        bearish.append("最近股價偏弱，買方力量還不夠。")

    # 成交量
    if (
        pd.notna(latest["Volume_MA5"])
        and latest["Volume_MA5"] > 0
        and latest["Volume"] > latest["Volume_MA5"] * 1.5
    ):
        bullish.append("今天成交量明顯增加，市場交易變得熱絡。")

    # ======================================
    # 8. 判斷提醒等級
    # ======================================

    status = "觀察中"
    status_color = "🟡"
    advice = "目前沒有明顯的上漲或下跌訊號，建議繼續觀察。"

    # 虧損警報優先
    if profit_percent is not None:

        if profit_percent <= -red_loss:
            status = "嚴重虧損警報"
            status_color = "🔴"
            advice = (
                f"目前比你的買進成本低了 "
                f"{abs(profit_percent):.2f}%。"
                "已經達到你設定的嚴重虧損提醒，請留意風險。"
            )

        elif profit_percent <= -yellow_loss:
            status = "虧損注意"
            status_color = "🟠"
            advice = (
                f"目前比你的買進成本低了 "
                f"{abs(profit_percent):.2f}%。"
                "股價已進入你設定的注意區間。"
            )

    # 技術指標判斷
    if status == "觀察中":

        if len(bearish) >= 2:
            status = "下跌風險偏高"
            status_color = "🔴"
            advice = "有多項指標顯示走勢偏弱，建議提高警覺。"

        elif len(bullish) >= 2:
            status = "可能開始轉強"
            status_color = "🟢"
            advice = "有多項指標開始轉強，可以留意後續走勢。"

    # ======================================
    # 9. 顯示重要資訊
    # ======================================

    st.subheader("💰 目前股票狀況")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "目前股價",
        f"{current_price:.2f} 元",
        f"{change_percent:+.2f}%"
    )

    col2.metric(
        "短期平均價格 MA5",
        f"{latest['MA5']:.2f}" if pd.notna(latest["MA5"]) else "資料不足"
    )

    col3.metric(
        "中期平均價格 MA20",
        f"{latest['MA20']:.2f}" if pd.notna(latest["MA20"]) else "資料不足"
    )

    col4.metric(
        "RSI",
        f"{latest['RSI']:.2f}" if pd.notna(latest["RSI"]) else "資料不足"
    )

    st.caption(
        f"股價資料時間：{price_time}｜資料類型：{price_source}"
    )

    # ======================================
    # 10. 個人損益
    # ======================================

    st.subheader("📦 我的持有損益")

    if buy_price > 0:

        c1, c2, c3 = st.columns(3)

        c1.metric("平均買進價格", f"{buy_price:.2f} 元")
        c2.metric("目前報酬率", f"{profit_percent:+.2f}%")

        c3.metric(
            "預估損益",
            f"{profit_money:+,.0f} 元"
        )

        st.caption("以上未計入手續費、交易稅及其他成本。")

    else:
        st.info("尚未設定買進價格，目前只分析股票本身的走勢。")

    # ======================================
    # 11. 股票提醒
    # ======================================

    st.divider()
    st.subheader("🚨 股票狀態提醒")

    st.markdown(f"### {status_color} {status}")
    st.info(advice)

    if bullish:
        with st.expander("🟢 為什麼可能上漲？"):
            for item in bullish:
                st.write("• " + item)

    if bearish:
        with st.expander("🔴 有哪些下跌風險？"):
            for item in bearish:
                st.write("• " + item)

    # ======================================
    # 12. 避免一直重複通知
    # ======================================

    if "last_alert" not in st.session_state:
        st.session_state.last_alert = status

    elif status != st.session_state.last_alert:

        st.toast(
            f"00403A 狀態改變：{status}",
            icon="🔔"
        )

        # Windows 電腦發出提示音
        if platform.system() == "Windows":
            try:
                import winsound
                winsound.MessageBeep()
            except Exception:
                pass

        st.session_state.last_alert = status

    # ======================================
    # 13. 股票走勢圖
    # ======================================

    st.divider()
    st.subheader("📈 股價走勢圖")

    chart_data = daily.tail(90)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=chart_data.index,
        y=chart_data["Close"],
        name="每日收盤價",
        line=dict(width=2)
    ))

    fig.add_trace(go.Scatter(
        x=chart_data.index,
        y=chart_data["MA5"],
        name="MA5 短期平均",
        line=dict(width=1.5)
    ))

    fig.add_trace(go.Scatter(
        x=chart_data.index,
        y=chart_data["MA20"],
        name="MA20 中期平均",
        line=dict(width=1.5)
    ))

    fig.update_layout(
        title="00403A 最近90個交易日",
        xaxis_title="日期",
        yaxis_title="價格（元）",
        hovermode="x unified",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    # ======================================
    # 14. RSI 圖表
    # ======================================

    st.subheader("📊 RSI 強弱分析")

    rsi_fig = go.Figure()

    rsi_fig.add_trace(go.Scatter(
        x=chart_data.index,
        y=chart_data["RSI"],
        name="RSI",
        line=dict(width=2)
    ))

    rsi_fig.add_hline(
        y=70,
        line_dash="dash",
        annotation_text="偏熱區"
    )

    rsi_fig.add_hline(
        y=30,
        line_dash="dash",
        annotation_text="偏弱區"
    )

    rsi_fig.update_layout(
        height=300,
        yaxis_title="RSI"
    )

    st.plotly_chart(rsi_fig, use_container_width=True)

    # ======================================
    # 15. MACD 圖表
    # ======================================

    st.subheader("📉 MACD 動能分析")

    macd_fig = go.Figure()

    macd_fig.add_trace(go.Scatter(
        x=chart_data.index,
        y=chart_data["MACD"],
        name="MACD"
    ))

    macd_fig.add_trace(go.Scatter(
        x=chart_data.index,
        y=chart_data["MACD_Signal"],
        name="訊號線"
    ))

    macd_fig.update_layout(height=300)

    st.plotly_chart(macd_fig, use_container_width=True)

    # ======================================
    # 16. 最新資料表
    # ======================================

    st.subheader("📋 最近10個交易日資料")

    show_data = daily.tail(10)[
        ["Open", "High", "Low", "Close", "Volume", "MA5", "MA20", "RSI"]
    ].copy()

    st.dataframe(
        show_data.round(2),
        use_container_width=True
    )

    st.divider()

    st.caption(
        "本程式僅提供技術分析與風險提醒，不保證股價漲跌，"
        "不構成投資建議。Yahoo Finance 資料可能延遲或不完整。"
    )

except Exception as e:

    st.error("目前讀取股票資料時發生問題。")
    st.write("請確認網路連線，或稍後重新整理。")
    st.caption(f"技術錯誤訊息：{e}")
