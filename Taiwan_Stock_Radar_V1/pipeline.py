"""台股期末專題。python pipeline.py --help 查看資料流程。"""
import argparse, json, re, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta, datetime
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FIELDS = ['ret5','ret20','vol_ratio','risk20','group_strength5']
NAMES = ['5 日報酬','20 日報酬','量比（5 日 / 20 日）','20 日波動','5 日相對族群強弱']
SRC = {
    'TWSE': 'https://www.twse.com.tw/zh/trading/historical/mi-index.html',
    'TPEX': 'https://www.tpex.org.tw/zh-tw/mainboard/trading/info/mi-pricing.html',
}
CACHE = ROOT / 'market_cache'
def get_json(day, market, pause, refresh=False):
    path = CACHE / f'{market}-{day}.json'
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding='utf-8'))
    if market == 'TWSE':
        base = 'https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX'
        params = dict(date=day.strftime('%Y%m%d'), type='ALLBUT0999', response='json')
    else:
        base = 'https://www.tpex.org.tw/www/zh-tw/afterTrading/otc'
        params = dict(date=day.strftime('%Y/%m/%d'), type='AL', id='', response='json')
    for attempt in range(3):
        try:
            time.sleep(pause*(attempt+1))
            req=Request(base+'?'+urlencode(params),headers={'User-Agent':'Mozilla/5.0', 'Accept':'application/json'})
            with urlopen(req,timeout=9) as r:
                obj=json.load(r)
            if not isinstance(obj,dict):
                raise ValueError('未知格式')
            # Guard against an API returning the current date instead of the requested date.
            exact_date = obj.get('date')
            if exact_date is not None:
                digits = re.sub('[^0-9]', '', str(exact_date))
                accepted = {day.strftime('%Y%m%d'), f'{day.year-1911}{day.month:02d}{day.day:02d}'}
                if len(digits) in (7,8) and digits not in accepted:
                    raise ValueError(f'交易所回傳其他日期：{exact_date}')
            path.parent.mkdir(exist_ok=True)
            # Do not cache an empty response for today's date (could be before close).
            if obj.get('tables') or day < datetime.now(ZoneInfo('Asia/Taipei')).date():
                path.write_text(json.dumps(obj,ensure_ascii=False),encoding='utf-8')
            return obj
        except (ValueError, OSError) as exc:
            err = exc
    raise RuntimeError(f'{market} {day}: {err}')

def extract(obj, market, day, symbols):
    tables = obj.get('tables') or []
    def col(names, keys):
        return next((i for i,n in enumerate(names) if n in keys),None)
    quote=[]
    for t in tables:
        labels = [re.sub(r'\s', '', str(x)) for x in t.get('fields', [])]
        ids = [col(labels,keys) for keys in [
            {'證券代號','代號','股票代號'}, {'開盤價','開盤'}, {'收盤價','收盤'},
            {'成交股數','成交股數(股)','成交股數（股）'}]]
        if None not in ids:
            quote.append((t.get('data',[]),ids))
    if not quote and any(t.get('data') for t in tables):
        raise ValueError(f'{market} {day}: 找不到行情欄位，請保留原始資料檢查格式')
    out=[]
    for data, (ic,io,iz,iv) in quote:
        for row in data:
            if len(row)<=max(ic,io,iz,iv):
                continue
            symbol=str(row[ic]).strip()
            if symbol in symbols:
                out.append((str(day),symbol,row[io],row[iz],row[iv], market))
    return out

def real_data(a,u):
    out=[]; errs=[]
    d=date.fromisoformat(a.start); end=date.fromisoformat(a.end)
    if d>end: raise ValueError('開始日期不可晚於結束日期')
    pools={market:set(u.loc[u.market.eq(market),'symbol']) for market in SRC}
    # One sequential worker per market: conservative rate + local cache.
    def market_run(m):
        rows=[]; errors=[]; days=set()
        for i in range((end-d).days+1):
            day=d+timedelta(i)
            if day.weekday()>4: continue
            try:
                obj = get_json(day,m,a.pause,refresh=day==end)
                data=extract(obj,m,day,pools[m])
                if data:
                    days.add(str(day)); rows.extend(data)
            except (ValueError,RuntimeError) as exc:
                errors.append((str(day),str(exc)))
                if len(errors)>=3 and not days: break
        return rows,errors,days
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(market_run,SRC))
    for rows, errors, _ in results:
        out.extend(rows); errs.extend(errors)
    # A missing market or failed trading day would bias the ranking; don't silently replace its data.
    if errs or any(not days for _,_,days in results):
        errfile=ROOT/'market_errors.txt'
        errfile.write_text('\n'.join(f'{d} {e}' for d,e in errs) or '未取得其中一個市場的有效行情',encoding='utf-8')
        raise ValueError(f'市場下載未完成，沒有改寫網站；詳細紀錄：{errfile.name}')
    if results[0][2] != results[1][2]:
        delta=sorted(results[0][2]^results[1][2])
        raise ValueError('兩個市場的有效交易日期不同，先確認兩方資料完整：'+', '.join(delta[:12]))
    return pd.DataFrame(out,columns=['date','symbol','open','close','volume','source'])

def demo_data(u):
    # Completely fictional data & symbols; never used as market observations.
    rng=np.random.default_rng(114512)
    ds=pd.bdate_range('2023-01-02',periods=540)
    rows=[]
    gdrift={g:rng.normal(.0002,.007,len(ds)) for g in u.group.unique()}
    for i, row in enumerate(u.itertuples(index=False)):
        p=40+i
        for j, d in enumerate(ds):
            mu=gdrift[row.group][j]
            op=p*(1+rng.normal(0,.0035))
            p=op*(1+mu+rng.normal(0,.012))
            vol=abs(rng.normal(950000,260000))*(1+6*abs(mu))
            rows.append((d.strftime('%Y-%m-%d'),row.symbol,round(op,2),round(p,2),round(vol),'模擬'))
    rows.extend([rows[3],('2023-01-02',u.symbol.iloc[0],'--','--','0','模擬')])
    return pd.DataFrame(rows,columns=['date','symbol','open','close','volume','source'])

def clean(raw,u):
    df=raw.copy()
    n=len(df)
    df['date']=pd.to_datetime(df['date'],format='%Y-%m-%d',errors='coerce')
    df['symbol']=df['symbol'].astype('string').str.strip()
    for c in ['open','close','volume']:
        df[c]=pd.to_numeric(df[c].astype('string').str.replace(',','',regex=False),errors='coerce').astype(float)
    df=df.dropna(subset=['date','symbol','open','close','volume'])
    df=df[np.isfinite(df[['open','close','volume']]).all(axis=1)&(df.open>0)&(df.close>0)&(df.volume>0)]
    bad=n-len(df)
    bef=len(df)
    df=df.drop_duplicates(['date','symbol'],keep='last')
    dup=bef-len(df)
    df=df.merge(u,on='symbol',how='inner',validate='many_to_one').sort_values(['symbol','date'])
    return df,{'原始列數':n,'無有效行情／格式錯誤':bad,'同股同日重複':dup,
               '不在設定的股票池':n-bad-dup-len(df),'清理後列數':len(df)}

def features(df):
    if df.empty: raise ValueError('沒有可用資料')
    market_days=pd.DatetimeIndex(sorted(df.date.unique()))
    ids=pd.Series(np.arange(len(market_days)),index=market_days)
    blocks=[]
    for _,f in df.groupby('symbol',sort=False):
        f=f.copy()
        # Missing bars create a new segment. A split/ex-dividend proxy also resets return windows.
        # Use official adjustment datasets in a production version; this is only the V1 data-quality guard.
        jump=(f.open/f.close.shift()-1).abs().gt(.13)
        seq=f.date.map(ids)
        boundary=seq.diff().ne(1)|jump
        f['segment']=boundary.cumsum()
        for _,g in f.groupby('segment',sort=False):
            g=g.copy()
            ret=g.close.pct_change(fill_method=None)
            g['ret5']=g.close.pct_change(5,fill_method=None)
            g['ret20']=g.close.pct_change(20,fill_method=None)
            g['vol_ratio']=g.volume.rolling(5).mean()/g.volume.rolling(20).mean()
            g['risk20']=ret.rolling(20).std()
            g['target']=g.close.shift(-1)/g.open.shift(-1)-1
            g['target_date']=g.date.shift(-1)
            blocks.append(g)
    f=pd.concat(blocks,ignore_index=True)
    f['group_strength5']=f.ret5-f.groupby(['date','group']).ret5.transform('mean')
    return f.replace([np.inf,-np.inf],np.nan),market_days

def top_ret(f,col):
    # Universe benchmark is long-only, constant-size per signal day, before costs.
    return f.sort_values(['date',col,'symbol'],ascending=[True,False,True]).groupby('date').head(3).groupby('date').target.mean()

def build(raw,u,a,is_demo):
    df, q=clean(raw,u)
    f, dates=features(df)
    lab=f.dropna(subset=FIELDS+['target','target_date']).copy()
    dates_used=pd.DatetimeIndex(lab.date.unique()).sort_values()
    if len(dates_used)<40: raise ValueError('可用日期少於 40 天；拉長資料區間再試。')
    split=dates_used[int(len(dates_used)*.8)]
    train=lab[lab.target_date.lt(split)].copy()
    test=lab[lab.date.ge(split)].copy()
    if train.empty or test.empty: raise ValueError('訓練或測試資料不足。')
    model=make_pipeline(StandardScaler(),LinearRegression())
    model.fit(train[FIELDS],train.target)
    test['pred']=model.predict(test[FIELDS])
    latest=f[f.date.eq(dates[-1])].dropna(subset=FIELDS).copy()
    if latest.empty: raise ValueError('最新交易日沒有足夠歷史特徵；網站未更動。')
    latest['pred']=model.predict(latest[FIELDS])
    # Choose strongest absolute standardized feature contribution as a transparent explanation.
    effects=model[0].transform(latest[FIELDS])*model[1].coef_
    indexes=np.argmax(np.abs(effects),axis=1)
    latest['reason']=[NAMES[j]+('提高預估' if effects[i,j]>=0 else '拉低預估') for i,j in enumerate(indexes)]
    ranks=[]
    for g,sub in latest.groupby('group'):
        ranks.append(dict(group=g,mean=float(sub.pred.mean()*100),n=len(sub),stocks=[
            {'symbol':x.symbol,'name':x.name,'market':x.market,'pred':float(x.pred*100),'reason':x.reason}
            for x in sub.sort_values(['pred','symbol'],ascending=[False,True]).itertuples(index=False)]))
    q['完整特徵與次日標籤']=len(lab)
    q['切分交界排除（避免資料洩漏）']=int(len(lab)-len(train)-len(test))
    q['訓練列數']=len(train); q['測試列數']=len(test)
    q['最新日有足夠資料的股票']=len(latest)
    ev=pd.DataFrame({'model':top_ret(test,'pred'),'momentum':top_ret(test,'ret5'),
                     'all':test.groupby('date').target.mean()}).dropna()
    cm=(1+ev).cumprod().sub(1)*100
    corr=train[FIELDS+['target']].corr().fillna(0)
    err=float(np.abs(test.pred-test.target).mean()*100)
    base=float(np.abs(test.target).mean()*100)
    p=test[['pred','target']].sample(n=min(700,len(test)),random_state=7)
    pack=dict(mode='demo' if is_demo else ('exchange' if a.live else 'csv'),asof=str(dates[-1].date()),
        sourceLabel='合成資料' if is_demo else ('TWSE / TPEx 官方日行情' if a.live else a.csv_label),
        start=str(dates[0].date()),split=str(split.date()),stocks=len(u),quality=q,
        ranks=sorted(ranks,key=lambda x:-x['mean']), metrics={'mae':err,'zero':base,
          'model':float(ev.model.mean()*100),'momentum':float(ev.momentum.mean()*100),
          'all':float(ev['all'].mean()*100),'days':len(ev)},
        labels=NAMES+['次日報酬'],corr=corr.to_numpy().round(3).tolist(),
        dots=(p.to_numpy(dtype=float)*100).round(3).tolist(),
        curve=[[str(i.date()),*map(float,x)] for i,x in zip(cm.index,cm.to_numpy())])
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'data.js').write_text('window.MARKET_DATA = '+json.dumps(pack,ensure_ascii=False,allow_nan=False)+';\n',encoding='utf-8')
    staging=ROOT/'analysis'
    staging.mkdir(exist_ok=True)
    raw.to_csv(staging/'raw.csv',index=False,encoding='utf-8-sig')
    df.to_csv(staging/'clean.csv',index=False,encoding='utf-8-sig')
    test[['date','target_date','symbol','group','pred','target']].to_csv(staging/'test_predictions.csv',index=False,encoding='utf-8-sig')
    corr.to_csv(staging/'train_correlation.csv',encoding='utf-8-sig')
    print(f'{pack["mode"]}: {len(df)} clean / {len(test)} test / {len(latest)} ranked. {a.out/"data.js"}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--demo',action='store_true',help='用明確標示的模擬資料驗證完整流程')
    m.add_argument('--live',action='store_true',help='下載指定區間的上市櫃官方歷史日行情')
    m.add_argument('--csv',type=Path,help='使用已取得的行情 CSV；日期格式 YYYY-MM-DD')
    p.add_argument('--start',default='2025-10-01')
    p.add_argument('--end',default=str(datetime.now(ZoneInfo('Asia/Taipei')).date()-timedelta(days=1)))
    p.add_argument('--pause',type=float,default=.45)
    p.add_argument('--csv-label',default='自備 CSV') 
    p.add_argument('--out',type=Path,default=ROOT/'docs')
    p.add_argument('--universe',type=Path,default=ROOT/'universe.csv')
    a=p.parse_args()
    u=pd.read_csv(a.universe,dtype={'symbol':str})
    if not {'symbol','name','group','market'}<=set(u) or u.symbol.duplicated().any() or not set(u.market)<=set(SRC):
        p.error('股票池須含唯一 symbol,name,group,market；market 填 TWSE 或 TPEX。')
    if a.live and a.pause<.3: p.error('官方來源至少間隔 0.3 秒。')
    if a.demo:
        u['symbol']=[f'DEMO{i+1:02}' for i in range(len(u))]
        u['name']=[f'模擬成分 {i+1:02}' for i in range(len(u))]
    try:
        raw=demo_data(u) if a.demo else real_data(a,u) if a.live else pd.read_csv(a.csv,dtype={'symbol':str})
        if not {'date','symbol','open','close','volume'}<=set(raw): raise ValueError('CSV 欄位缺少 date,symbol,open,close,volume。')
        build(raw,u,a,a.demo)
    except (ValueError,OSError) as e:
        p.exit(1,'執行停止：'+str(e)+'\n')
if __name__=='__main__': main()
