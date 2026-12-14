# 00403A 股票模擬交易

使用歷史 5 分鐘行情回放，模擬 00403A 的 IPO 認購持倉、賣出與買回，並比較 Ridge 策略和持有績效。模擬結果會寫入本機 CSV 和 Excel。程式只做歷史模擬，不會送出真實委託。

## Windows 啟動方式

1. 在此資料夾執行 `python -m pip install -r requirements.txt` 安裝套件。
2. 建立 `data/` 資料夾，放入自己的 `00403A_yuanta_5m.csv`。原本 E 槽專案可從同名的 `data/` 複製。CSV 第一欄為時間，價格與成交量欄位為 `Open,High,Low,Close,Volume`。以台北時間記錄 5 分鐘 K 線，時間戳記為每根 K 線結束時刻。
3. 雙擊 `啟動股票模擬交易.bat`，結果寫到 `data/00403A_模擬交易紀錄.csv` 和對應的 Excel 檔。

程式可透過 Yahoo Finance 補齊部分歷史行情，啟動時仍需本機的歷史行情 CSV。執行時不需安裝元大 SDK。
