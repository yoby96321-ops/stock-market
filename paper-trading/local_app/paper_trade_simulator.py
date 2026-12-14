"""00403A historical-similar-session paper-trading backtest. Never places real orders."""
from __future__ import annotations
import math
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
import pandas as pd
from next_day_model import predict_pairs
from historical_news import search_news_for_day
from ridge_portfolio import compare_ridge_portfolios

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "00403A_yuanta_5m.csv"
YAHOO_CACHE = ROOT / "data" / "00403A_模擬補充行情_5m.csv"
DEFAULT_OUTPUT = ROOT / "data" / "00403A_模擬交易紀錄.csv"
BAR_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
TAIPEI = "Asia/Taipei"

def load_bars(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"找不到歷史 5 分 K：{path}")
    frame = clean_bars(pd.read_csv(path, index_col=0))
    if frame.empty:
        raise ValueError("CSV 沒有可用的 5 分 K。")
    return frame


def clean_bars(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, errors="coerce"))
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert(TAIPEI).tz_localize(None)
    frame = frame[~frame.index.isna()].sort_index()
    missing = [c for c in BAR_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("CSV 缺少欄位：" + "、".join(missing))
    for col in BAR_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.replace([float("inf"), -float("inf")], float("nan")).dropna(subset=BAR_COLUMNS)
    frame = frame[(frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    frame = frame[frame["Volume"] >= 0]
    frame = frame[(frame["High"] >= frame[["Open", "Low", "Close"]].max(axis=1)) & (frame["Low"] <= frame[["Open", "High", "Close"]].min(axis=1))]
    return frame.loc[~frame.index.duplicated(keep="last"), BAR_COLUMNS]


def regular_grid(day, first="09:05", last="13:30") -> pd.DatetimeIndex:
    return pd.date_range(f"{day} {first}", f"{day} {last}", freq="5min")


def refresh_replay_bars(local: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Supplement missing sessions without writing to the publisher's CSV."""
    local, local_days = complete_sessions(local[local.index.date < cutoff])
    local["來源"] = "元大 SPARK 5 分 K"
    cached = pd.DataFrame(columns=BAR_COLUMNS, index=pd.DatetimeIndex([], name="Time"))
    if YAHOO_CACHE.exists():
        try:
            cached = load_bars(YAHOO_CACHE)
            cached, _ = complete_sessions(cached)
        except (ValueError, OSError) as exc:
            print(f"無法讀取補充行情快取：{exc}")
            cached = pd.DataFrame(columns=BAR_COLUMNS, index=pd.DatetimeIndex([], name="Time"))
    cached_days = set(local_days)
    cached = cached[cached.index.date < cutoff]
    cached_days.update(cached.index.date)
    first = max(local_days[0], cutoff - timedelta(days=59))
    additions = []
    expected = set()
    try:
        import yfinance as yf

        ticker = yf.Ticker("00403A.TW")
        history_options = dict(
            start=first.isoformat(), end=cutoff.isoformat(),
            auto_adjust=False, actions=False, timeout=12, raise_errors=True,
        )
        daily = clean_bars(ticker.history(interval="1d", **history_options))
        daily = daily[(daily.index.date >= first) & (daily.index.date < cutoff)]
        if daily.empty:
            raise ValueError("Yahoo Finance 未回傳可核對的日線。")
        expected = set(daily.index.date)
        if max(cached_days) > max(expected):
            print("Yahoo Finance 日線比已有行情舊，保留較新的本機資料。")
        wanted = expected - cached_days
        if wanted:
            bars = clean_bars(ticker.history(
                interval="5m", **{**history_options, "start": min(wanted).isoformat()}
            ))
            closes = dict(zip(daily.index.date, daily["Close"]))
            for day, group in bars.groupby(bars.index.date, sort=True):
                if day not in wanted:
                    continue
                # Yahoo labels the opening time of each bar. Yuanta labels its end.
                grid = regular_grid(day, "09:00", "13:25")
                if not grid.isin(group.index).all():
                    continue
                regular = group.loc[grid].copy()
                auction_time = grid[-1] + pd.Timedelta(minutes=5)
                if auction_time in group.index:
                    auction = group.loc[auction_time]
                    regular.loc[grid[-1], "High"] = max(regular.iloc[-1]["High"], auction["High"])
                    regular.loc[grid[-1], "Low"] = min(regular.iloc[-1]["Low"], auction["Low"])
                    regular.loc[grid[-1], "Close"] = auction["Close"]
                    regular.loc[grid[-1], "Volume"] += auction["Volume"]
                if not math.isclose(regular.iloc[-1]["Close"], closes[day], abs_tol=0.0001):
                    continue
                regular.index += pd.Timedelta(minutes=5)
                additions.append(regular)
                cached_days.add(day)
    except Exception as exc:
        print(f"Yahoo Finance 行情更新未完成，改用已取得的行情（{type(exc).__name__}）：{exc}")

    if additions:
        cached = pd.concat([cached, *additions]).sort_index()
        cached.index.name = "Time"
        try:
            with NamedTemporaryFile(dir=YAHOO_CACHE.parent, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                cached.to_csv(temporary)
                temporary.replace(YAHOO_CACHE)
            finally:
                temporary.unlink(missing_ok=True)
        except OSError as exc:
            print(f"這次已補抓行情，但快取無法保存：{exc}")
        print(f"已補入 {len(additions)} 個 Yahoo Finance 交易日。")

    missing = sorted(expected - cached_days)
    if missing:
        print(f"下列交易日缺少可核對的 5 分 K，本次略過：{', '.join(map(str, missing))}")
    if expected:
        print(f"Yahoo Finance 回傳的最近交易日：{max(expected)}。")
    cached = cached[~pd.Index(cached.index.date).isin(local_days)].copy()
    cached["來源"] = "Yahoo Finance 5 分 K"
    return pd.concat([local, cached]).sort_index() if not cached.empty else local

def complete_sessions(intraday: pd.DataFrame):
    bars = intraday.copy()
    bars["__day"] = bars.index.date
    keep, days = [], []
    for day, group in bars.groupby("__day", sort=True):
        grid = regular_grid(day)
        if grid.isin(group.index).all():
            keep.append(group.loc[grid].drop(columns="__day"))
            days.append(day)
    if not keep:
        raise ValueError("沒有完整交易日可回測。每個有效日需有 09:05 到 13:30 的 54 根 5 分 K。")
    return pd.concat(keep).sort_index(), days

def make_daily(bars: pd.DataFrame):
    daily = bars.groupby(bars.index.date).agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"})
    daily.index = pd.DatetimeIndex(pd.to_datetime(daily.index)); daily.index.name = "Date"
    return daily

def at_or_after(group: pd.DataFrame, hhmm: str):
    matches = group[group.index.strftime("%H:%M") >= hhmm]
    return None if matches.empty else matches.iloc[0]

def simulate(intraday, initial_cash, position_pct, fee_pct, tax_pct, slippage_pct, min_win_rate=55.0):
    bars, sessions = complete_sessions(intraday)
    daily = make_daily(bars)
    cash, realized, rows = float(initial_cash), 0.0, []
    for day in sessions:
        today = bars[bars.index.date == day].sort_index()
        prior_daily, prior_bars = daily[daily.index.date < day], bars[bars.index.date < day]
        prior_date = prior_daily.index[-1].date().isoformat() if not prior_daily.empty else "無"
        rec = {"日期":day.isoformat(),"決策":"觀望","為什麼":"","資料來源":f"data/00403A_yuanta_5m.csv（元大5分K；只用 {prior_date} 以前資料）","下單數量(股)":0,"買入時間":"","賣出時間":"","買入價格(元)":"","賣出價格(元)":"","手續費(元)":0.0,"交易稅(元)":0.0,"今日盈虧(元)":0.0,"累計已實現盈虧(元)":round(realized,2),"剩餘現金(元)":round(cash,2),"期末持股(股)":0,"期末資產(元)":round(cash,2)}
        if prior_daily.empty or prior_bars.empty:
            rec["為什麼"]="前期歷史資料不足，無法建立相似日訊號。"; rows.append(rec); continue
        try:
            signals, n_hist = predict_pairs(prior_daily,prior_bars,source_day=prior_daily.index[-1],fee_pct=fee_pct,tax_pct=tax_pct,min_sessions=20,min_win_rate=min_win_rate)
        except Exception as exc:
            rec["為什麼"]=f"模型計算失敗，當日不交易：{type(exc).__name__}: {exc}"; rows.append(rec); continue
        if signals.empty:
            rec["為什麼"]=f"可用歷史交易日 {n_hist} 筆；沒有同時達到勝率 {min_win_rate:.0f}% 且扣除手續費、交易稅後平均報酬為正的時段。"; rows.append(rec); continue
        signals=signals.sort_values(["平均淨報酬(%)","歷史勝率(%)"],ascending=False)
        signal=signals.iloc[0]
        expected=float(signal["平均淨報酬(%)"])-2*slippage_pct
        rec["為什麼"]=(f"候選 {signal['建議進場時間']} 買、{signal['建議出場時間']} 賣；相似日 {int(signal['相似交易日'])} 筆、歷史勝率 {signal['歷史勝率(%)']:.1f}%，模型平均淨報酬 {signal['平均淨報酬(%)']:.3f}%，估滑價後 {expected:.3f}%。")
        if expected<=0:
            rec["為什麼"]+=" 滑價後期望報酬不為正，故觀望。"; rows.append(rec); continue
        buybar=at_or_after(today,str(signal["建議進場時間"]))
        sellbar=at_or_after(today,str(signal["建議出場時間"]))
        if buybar is None or sellbar is None or sellbar.name<=buybar.name:
            rec["為什麼"]+=" 當日缺少完整進出場價，故不假設成交。"; rows.append(rec); continue
        buy=float(buybar["Close"])*(1+slippage_pct/100)
        sell=float(sellbar["Close"])*(1-slippage_pct/100)
        shares=math.floor(cash*position_pct/100/(buy*(1+fee_pct/100)))
        if shares<=0:
            rec["為什麼"]+=" 可用資金不足以買進 1 股。"; rows.append(rec); continue
        bnot,snot=shares*buy,shares*sell
        bfee,sfee=bnot*fee_pct/100,snot*fee_pct/100
        tax=snot*tax_pct/100
        pnl=snot-bnot-bfee-sfee-tax
        cash+=pnl; realized+=pnl
        rec.update({"決策":"模擬買進後賣出","下單數量(股)":shares,"買入時間":buybar.name.strftime("%H:%M"),"賣出時間":sellbar.name.strftime("%H:%M"),"買入價格(元)":round(buy,4),"賣出價格(元)":round(sell,4),"手續費(元)":round(bfee+sfee,2),"交易稅(元)":round(tax,2),"今日盈虧(元)":round(pnl,2),"累計已實現盈虧(元)":round(realized,2),"剩餘現金(元)":round(cash,2),"期末資產(元)":round(cash,2)})
        rows.append(rec)
    result = pd.DataFrame(rows)
    result.insert(1, "最低歷史勝率門檻(%)", min_win_rate)
    return result

def simulate_ipo(intraday, initial_capital=50000.0, shares=5000, ipo_price=10.0,
                 fee_pct=0.14, tax_pct=0.1, slippage_pct=0.05):
    """Replay the IPO position using only completed intraday bars available then.

    A short/long moving-average trend signal is calculated at each completed
    5-minute bar and traded at the next bar's open. No same-bar or future data
    is used. News is filtered by the execution bar's opening time.
    """
    bars, sessions = complete_sessions(intraday)
    news_cache = ROOT / "data" / "historical_news_cache"
    cash = 0.0
    held = 0
    rows = []
    entry_cost = shares * ipo_price
    if abs(entry_cost - initial_capital) > 0.01:
        raise ValueError("IPO 起始設定不一致：認購股數 × 認購價必須等於初始本金。")
    for i, day in enumerate(sessions):
        today = bars[bars.index.date == day].sort_index()
        news_rows = search_news_for_day(day, news_cache / f"{day.isoformat()}.csv")
        close_price = float(today.iloc[-1]["Close"])
        action_list = []
        reason_list = []
        if i == 0:
            held = shares
            action_list.append("IPO認購持有")
            reason_list.append(f"起始認購 {shares} 股 × {ipo_price:.2f} 元，投入 {initial_capital:.0f} 元。")
        # Each signal uses bars through t-1 and, if triggered, executes at bar t open.
        for j in range(20, len(today)):
            prior = today.iloc[:j]
            closes = prior["Close"].astype(float)
            ma5 = float(closes.tail(5).mean())
            ma20 = float(closes.tail(20).mean())
            prior_close = float(closes.iloc[-1])
            execution_open = float(today.iloc[j]["Open"])
            stamp = today.index[j] - pd.Timedelta(minutes=5)
            decision_time = pd.Timestamp(stamp)
            if decision_time.tzinfo is None:
                decision_time = decision_time.tz_localize("Asia/Taipei")
            else:
                decision_time = decision_time.tz_convert("Asia/Taipei")
            visible_news = [
                n for n in news_rows
                if pd.Timestamp(n["published_at"]).tz_convert("Asia/Taipei") <= decision_time
            ]
            negative_news = any(any(k in n["title"] for k in ("重挫", "暴跌", "利空", "下修", "賣超")) for n in visible_news)
            news_title = "；".join(n["title"] for n in visible_news[-3:])
            if held and ((ma5 < ma20 and prior_close < ma20) or negative_news):
                price = execution_open * (1-slippage_pct/100)
                cash += held * price * (1-fee_pct/100-tax_pct/100)
                action_list.append(f"{stamp:%H:%M} 賣出")
                reason_list.append(f"前一根 K 線 MA5 {ma5:.2f} < MA20 {ma20:.2f}，且收盤低於 MA20；下一根開盤成交。當時可見新聞：{news_title or '無可用歷史新聞紀錄'}。")
                held = 0
            elif not held and ma5 > ma20 and prior_close > ma20 and not negative_news:
                price = execution_open * (1+slippage_pct/100)
                qty = int(cash / (price*(1+fee_pct/100)))
                if qty > 0:
                    cash -= qty * price * (1+fee_pct/100)
                    held = qty
                    action_list.append(f"{stamp:%H:%M} 買回 {qty} 股")
                    reason_list.append(f"前一根 K 線 MA5 {ma5:.2f} > MA20 {ma20:.2f}，且收盤高於 MA20；下一根開盤成交。當時可見新聞：{news_title or '無可用歷史新聞紀錄'}。")
        action = "；".join(action_list) if action_list else ("持有" if held else "持有現金")
        reason = " | ".join(reason_list) if reason_list else ("當日 5 分 K 未出現 MA5/MA20 交叉條件，維持原持倉。" if len(today) >= 20 else "當日 K 線不足 20 根，維持原持倉。")
        market_value = held * close_price
        equity = cash + market_value
        rows.append({"日期": day.isoformat(), "決策": action, "決策依據": reason,
                     "當日新聞標題": "；".join(n["title"] for n in news_rows),
                     "新聞來源": "Google News RSS（搜尋結果非完整歷史新聞庫）" if news_rows else "當日查無可用新聞",
                     "現金(元)": round(cash,2),
                     "持有股數": held, "收盤價(元)": close_price,
                     "持股市值(元)": round(market_value,2), "帳戶總值(元)": round(equity,2),
                     "相對認購本金損益(元)": round(equity-initial_capital,2),
                     "資料來源": f"{today.iloc[0].get('來源', '元大 SPARK 5 分 K')}，依已完成的 K 線決策，於下一根開盤模擬成交"})
    return pd.DataFrame(rows)

def summarize(result: pd.DataFrame, initial_cash: float):
    equity = result["剩餘現金(元)"].astype(float)
    peak = pd.concat([pd.Series([initial_cash]), equity], ignore_index=True).cummax()
    curve = pd.concat([pd.Series([initial_cash]), equity], ignore_index=True)
    drawdown = (curve / peak - 1.0).min() * 100
    trades = result[result["下單數量(股)"] > 0]
    ending = float(equity.iloc[-1]) if not equity.empty else initial_cash
    return {"交易日": len(result), "交易天數": len(trades), "期末資金": ending,
            "盈虧": ending - initial_cash, "報酬率(%)": (ending / initial_cash - 1) * 100,
            "最大回撤(%)": float(drawdown), "獲利交易比例(%)": float((trades["今日盈虧(元)"] > 0).mean() * 100) if len(trades) else 0.0}

def ask_float(label, default, minimum=0):
    text=input(f"{label} [{default}]: ").strip()
    value=default if not text else float(text)
    if value<minimum: raise ValueError(f"{label}不可小於 {minimum}。")
    return value

def save_readable_excel(frame: pd.DataFrame, path: Path) -> Path:
    """Write a companion workbook with readable widths and wrapped text."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="逐日回測")
        sheet = writer.sheets["逐日回測"]
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="24476B")
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        for col_index, column in enumerate(frame.columns, start=1):
            values = [str(column)] + [str(v) for v in frame[column].dropna().head(200)]
            width = min(max(max((len(v) for v in values), default=10) + 2, 12), 46)
            if column in ("決策依據", "資料來源", "當日新聞標題"):
                width = 60
            sheet.column_dimensions[get_column_letter(col_index)].width = width
            for cell in sheet.iter_cols(min_col=col_index, max_col=col_index, min_row=2):
                for item in cell:
                    item.alignment = Alignment(vertical="top", wrap_text=True)
        sheet.row_dimensions[1].height = 30
    return path

def main():
    print("00403A IPO 認購持倉逐日模擬（只回測、不會下單）")
    print(f"行情檔：{DEFAULT_INPUT}")
    # Fixed IPO subscription baseline: five lots at NT per share.
    shares=5000
    ipo_price=10.0
    capital=shares*ipo_price
    fee=0.14
    tax=0.1
    slip=0.05
    print(f"起始持有 {shares:,} 股，認購價 {ipo_price:.2f} 元；手續費 {fee:.2f}%；賣出交易稅 {tax:.2f}%；單邊滑價 {slip:.2f}%。")
    cutoff = pd.Timestamp.now(tz=TAIPEI).date()
    print(f"正在檢查 {cutoff} 以前的完整交易日行情…")
    bars = refresh_replay_bars(load_bars(DEFAULT_INPUT), cutoff)
    print(f"回測行情期間：{bars.index[0].date()} 至 {bars.index[-1].date()}（台北時間）")
    comparison, signal = compare_ridge_portfolios(make_daily(bars), shares, fee, tax, slip)
    result=simulate_ipo(bars,capital,shares,ipo_price,fee,tax,slip)
    if not comparison.empty:
        result = result.merge(comparison, on="日期", how="left", validate="one_to_one")
        latest = comparison.iloc[-1]
        print("\n同期間 Ridge 策略比較（含模擬成本）")
        for column in ("Ridge調參資產(元)", "Ridge固定資產(元)", "一直持有資產(元)"):
            value = float(latest[column])
            print(f"{column} {value:,.2f}，報酬 {(value / capital - 1) * 100:+.2f}%")
        if signal:
            print(f"截至 {signal['as_of']} 選用 α={signal['alpha']:g}，下一交易日預測 {signal['prediction_pct']:+.2f}%。")
        else:
            print("最近交易日尚無 Ridge 訊號，請查看資料是否足夠。")
    DEFAULT_OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    output=DEFAULT_OUTPUT
    try:
        result.to_csv(output,index=False,encoding="utf-8-sig")
    except PermissionError:
        output=DEFAULT_OUTPUT.with_name(f"{DEFAULT_OUTPUT.stem}_{pd.Timestamp.now():%Y%m%d_%H%M%S}{DEFAULT_OUTPUT.suffix}")
        result.to_csv(output,index=False,encoding="utf-8-sig")
        print("原紀錄檔正在被其他程式使用，已改存為新檔。")
    ending=float(result["帳戶總值(元)"].iloc[-1])
    pnl=ending-capital
    # The decision field includes timestamps and can contain multiple actions
    # in one session, e.g. "10:45 賣出；13:10 買回 4,942 股".
    ntrades=sum(str(value).count("賣出") + str(value).count("買回") for value in result["決策"])
    print(f"\n完成：有效交易日 {len(result)} 天；模擬交易 {ntrades} 次")
    print(f"初始認購本金 {capital:,.2f} 元；目前帳戶總值 {ending:,.2f} 元")
    print(f"相對認購本金損益 {pnl:+,.2f} 元；報酬率 {pnl/capital*100:+.2f}%")
    print(f"CSV 輸出：{output}")
    try:
        excel_output = output.with_suffix(".xlsx")
        save_readable_excel(result, excel_output)
        print(f"易讀 Excel 輸出：{excel_output}")
    except ImportError:
        print("未安裝 openpyxl，略過易讀 Excel；CSV 仍已保存。")
    except PermissionError:
        excel_output = output.with_name(f"{output.stem}_{pd.Timestamp.now():%Y%m%d_%H%M%S}.xlsx")
        save_readable_excel(result, excel_output)
        print(f"Excel 原檔被占用，易讀版本另存為：{excel_output}")
    print("新聞依歷史搜尋結果與發布時間篩選。")

if __name__=="__main__":
    try: main()
    except (ValueError,OSError,ImportError) as exc: print(f"\n無法完成模擬：{exc}")
    input("\n按 Enter 關閉視窗…")


