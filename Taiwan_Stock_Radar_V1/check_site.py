from pathlib import Path
import json, sys
root=Path(__file__).parent
d=json.loads((root/'docs/data.js').read_text().split(' = ',1)[1].strip().removesuffix(';'))
assert len(d['ranks'])==5
assert d['quality']['清理後列數']>0 and d['quality']['測試列數']>0
assert d['metrics']['days']>0
assert d['curve'] and d['dots'] and d['corr']
if d['mode']=='demo':
    assert sum(g['n'] for g in d['ranks'])==46
    assert all(s['symbol'].startswith('DEMO') for g in d['ranks'] for s in g['stocks'])
    assert d['quality']['同股同日重複']==1 and d['quality']['無有效行情／格式錯誤']==1
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sys.exit('Data validated. Optional browser UI test requires playwright (not needed to use site).')
with sync_playwright() as p:
    browser=p.chromium.launch(args=['--no-sandbox'])
    page=browser.new_page(viewport={"width":390,"height":844})
    errs=[]
    page.on('pageerror',lambda ex:errs.append(str(ex)))
    page.goto((root/'docs/index.html').resolve().as_uri())
    assert page.locator('.group').count()==5
    assert page.locator('#stocks tr').count()==3
    page.locator('.group').filter(has_text='金融').click()
    assert '金融' in page.locator('#list-title').inner_text()
    page.locator('#limit').select_option('5')
    assert page.locator('#stocks tr').count()==5
    assert page.locator('svg').count()==2 and page.locator('.heat tbody tr').count()==6
    assert page.evaluate('document.documentElement.scrollWidth')<=390
    assert not errs,errs
    browser.close()
print('驗證完成：390 px 瀏覽器、切族群、切榜單長度、圖表與欄位')
