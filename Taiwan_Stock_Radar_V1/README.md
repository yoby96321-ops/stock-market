# 台股族群雷達（資料科學期末專題）
本機雙擊 `docs/index.html` 就能看展示。出廠的畫面是 2026-12-11 截止、以 Yahoo Finance 歷史行情產生的歷史快照。它不是即時行情或當日買賣指令。另可運行 --demo：代號 DEMO 開頭時即為合成資料，不是市場資料。網頁載入同資料夾的 data.js，不要只移動 index.html。**不要把展示資料當成期末分析的真實結果。**

## 隔日選股與盤中時段

在專案目錄執行以下命令開啟本機 Streamlit 頁面。若已安裝套件，可略過第一行。

```powershell
python -m pip install -r requirements.txt streamlit yfinance
python -m streamlit run radar_intraday.py
```

頁面讀取 `docs/data.js`，將預估報酬為正的個股依預估值排序，預設最多三檔。每檔用不晚於雷達基準日的日線和 5 分鐘行情，找最多 20 個相似日，計算次日進出場時段的歷史勝率與淨報酬。側欄可調整樣本門檻、勝率和交易成本。5 分鐘資料保存在 `intraday_cache/`，可隨每次開啟頁面補充。請依下節重建 `docs/data.js` 來更新雷達基準日。此頁的歷史時段統計尚未做整合策略的樣本外回測。

## 重建雷達資料
Windows PowerShell 在解壓縮後的專案目錄：
```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 pipeline.py --live --start 2025-10-01 --end 2026-12-11
```
需要連上臺灣兩家交易所。預設每市場使用一條工作流程，有保守間隔與市場本機快取，重新執行可接著使用快取。日期須涵蓋至少 40 個有完整特徵與次日標籤的日期；建議 1–2 年。若網站端點限制或資料不齊全，會停止，不用假資料替代真資料。來源見網站頁尾。也可改用自行下載並整合的上市櫃 CSV：
```powershell
py -3.11 pipeline.py --csv quotes.csv
```
CSV 須有 `date,symbol,open,close,volume`，日期 YYYY-MM-DD、量單位股。請備註來源、日期區間和市場覆蓋；系統不驗證自行匯入數據的可信度。

用 `py -3.11 pipeline.py --demo` 可離線重建模擬資料。完成後 `analysis/` 有原始 CSV、清理後 CSV、訓練相關矩陣、留出測試的實際／預測表。正式資料取得後才換成真實成果；兩種模式不可混稱。

## GitHub Pages
把專案放到自己的 GitHub repo，Settings → Pages → Deploy from a branch → 選 main 的 /docs。GitHub Pages 只展示 docs，不執行 Python；每次執行 Python 後才更新並提交 docs/data.js。請先確認行情資料的授權是否允許公開分發衍生內容。不要提交 market_cache、market_errors.txt 或不應公開的輸入。此包未部署，也未改動舊 00403A 專案。

## 題目／評估
- 五個族群共 46 檔固定股票池。不是全市場；可改 universe.csv 擴大。資安名單包含核心資安服務商和有資安產品、通路業務的供應商；不是官方分類或純資安營收篩選。檢查公司當年度公開資料再調整成分。
- 標籤為下一個有連續市場行情的交易日 `close/open-1`。當天收盤後才產出，不是即時盤中猜測。特徵為 5 / 20 日報酬、5 / 20 日平均量比、20 日波動、相對同族群的 5 日強弱。
- 清理日期／數值、零成交、缺值、重複。遇缺交易日或開盤相對前收跳動超過 13%，重設視窗。13% 是粗略資料品質規則，不能取代官方除權息／分割資料；未完整還原歷史股價。更嚴謹的正式研究可引入歷史調整因子。
- 以日期分出約 80% 訓練、20% 測試；切分交界標籤不跨入測試期，StandardScaler 只對訓練資料 fit。用訓練資料相關熱圖、留出實際 vs. 預測圖、模型前 3 vs. 近 5 日動能前 3 的歷史對照。固定現行名單可能有存活者偏差，圖表不扣滑價、稅費。
- 最近期個股先預測；族群按可用成分的平均預測收益排序。原因用最大標準化特徵貢獻顯示，不代表因果。排名不是投資指令，未預估正報酬時畫面有提醒。

若官方網站一次只能匯出少量資料，可選用附上的 Yahoo Finance 歷史報價匯入器。請先安裝 requirements，執行 `py -3.11 yahoo_csv.py --start 2025-07-01 --end 2026-12-11`，再執行 `py -3.11 pipeline.py --csv quotes.csv --csv-label "Yahoo Finance（調整後歷史行情）"`。該匯入器用調整收盤的比例同時調整開／收價，次日開到收的比例不變；交易量仍是原始成交量。這是第三方來源，不宣稱它等同官方行情，重新整理前先查服務與使用範圍。原始 CSV 不在網站發布資料夾內。
