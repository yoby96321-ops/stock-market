"""可選行情來源；資料由 Yahoo Finance 提供。執行後再用 pipeline.py --csv quotes.csv。"""
import argparse, csv, json, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen,Request
from zoneinfo import ZoneInfo

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',default='2025-07-01')
    p.add_argument('--end',default='2026-12-11')
    p.add_argument('--out',type=Path,default=Path('quotes.csv'))
    p.add_argument('--universe',type=Path,default=Path(__file__).with_name('universe.csv'))
    a=p.parse_args()
    tz=ZoneInfo('Asia/Taipei')
    ds,de=map(date.fromisoformat,(a.start,a.end))
    stamps=[int(datetime.combine(d,dtime(),tzinfo=tz).timestamp()) for d in [ds,de+timedelta(days=1)]]
    with a.universe.open(encoding='utf-8-sig',newline='') as f:
        universe=list(csv.DictReader(f))
    def fetch(row):
        sym=row['symbol']+('.TWO' if row['market']=='TPEX' else '.TW')
        base='https://query1.finance.yahoo.com/v8/finance/chart/'+sym
        query=urlencode(dict(period1=stamps[0],period2=stamps[1],interval='1d',events='div,splits'))
        for attempt in range(2):
            try:
                with urlopen(Request(base+'?'+query,headers={'User-Agent':'Mozilla/5.0','Accept':'application/json'}),timeout=11) as f:
                    x=json.load(f)['chart']['result'][0]
                t=x['timestamp']; q=x['indicators']['quote'][0]
                adjusted=x['indicators'].get('adjclose',[{}])[0].get('adjclose',[None]*len(t))
                if len(t)<20: raise ValueError('回傳日期太少')
                rows=[]
                for uni,o,c,v,adj in zip(t,q['open'],q['close'],q['volume'],adjusted):
                    d=datetime.fromtimestamp(uni,tz).date()
                    if ds<=d<=de:
                        factor=(adj/c) if adj is not None and c else 1
                        rows.append([str(d),row['symbol'],o*factor if o else None,c*factor if c else None,v,'Yahoo Finance'])
                if not rows: raise ValueError('區間內沒有資料')
                return rows,None
            except (OSError,ValueError,TypeError,KeyError,IndexError) as e:
                if attempt==0:time.sleep(1.0)
        return [],sym+': 行情讀取失敗，請查端點限制、股票代碼與上市櫃市場是否吻合'
    with ThreadPoolExecutor(6) as pool:
        results=list(pool.map(fetch,universe))
    errors=[e for _,e in results if e]
    if errors: raise SystemExit('\n'.join(errors)+'\n未改寫行情 CSV。')
    with a.out.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['date','symbol','open','close','volume','source'])
        for rows,_ in results:w.writerows(rows)
    print('下載完成：',len(results),'檔。',a.out)
if __name__=='__main__':main()
