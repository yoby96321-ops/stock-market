'use strict';
const get=id=>document.getElementById(id);
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const rate=n=>(n>0?'+':'')+n.toFixed(2)+'%';
const money=n=>n.toLocaleString('zh-TW');
const pct=n=>'<span class="'+(n<0?'neg':'pos')+'">'+rate(n)+'</span>';
function card(title,val,sub=''){return '<div class="kpi"><span>'+esc(title)+'</span><b>'+esc(val)+'</b><small>'+esc(sub)+'</small></div>';}
function axes(lo,hi,x,yy,ylab,xlab){
 const a=[0,.25,.5,.75,1].map(fr=>lo+fr*(hi-lo));
 return a.map(v=>`<line x1="55" x2="533" y1="${yy(v)}" y2="${yy(v)}" stroke="#dce7e7"/><text x="48" y="${yy(v)+4}" text-anchor="end" font-size="11">${v.toFixed(1)}</text>`).join('')+
 `<path d="M55 18V222H533" stroke="#737e83" fill="none"/><text x="8" y="20" font-size="11">${esc(ylab)}</text><text x="533" y="253" text-anchor="end" font-size="11">${esc(xlab)}</text>`;
}
function range(vals){
 const safe=vals.filter(Number.isFinite); const lo=Math.min(0,...safe),hi=Math.max(0,...safe), pad=Math.max((hi-lo)*.08,.2);return [lo-pad,hi+pad];
}
function plotCurve(d){
 const [lo,hi]=range(d.flatMap(x=>x.slice(1))); const x=i=>55+478*i/Math.max(d.length-1,1),y=v=>222-204*(v-lo)/(hi-lo);
 const colors=['#087c69','#a76621','#62788b'];
 let s=axes(lo,hi,x,y,'%','訊號日期');
 [1,2,3].forEach((j,k)=>{s+=`<polyline fill="none" stroke="${colors[k]}" stroke-width="2" points="${d.map((v,i)=>x(i)+','+y(v[j])).join(' ')}"/>`;});
 if(d.length)s+=`<text x="55" y="237" font-size="11">${esc(d[0][0])}</text><text x="531" y="237" text-anchor="end" font-size="11">${esc(d.at(-1)[0])}</text>`;
 return '<svg viewBox="0 0 550 260" role="img" aria-label="累積模擬報酬比較">'+s+'</svg><small class="sub">綠：模型前 3　／　橘：5 日動能前 3　／　灰：股票池等權</small>';
}
function plotDots(d){
 const [lo,hi]=range(d.flat()); const x=v=>55+478*(v-lo)/(hi-lo),y=v=>222-204*(v-lo)/(hi-lo);
 let s=axes(lo,hi,x,y,'實際','預測')+`<line x1="${x(lo)}" x2="${x(hi)}" y1="${y(lo)}" y2="${y(hi)}" stroke="#526d72" stroke-dasharray="4 4"/>`;
 s+=d.map(([p,t])=>`<circle cx="${x(p)}" cy="${y(t)}" r="2.2" fill="#0b7e70" opacity=".35"/>`).join('');
 s+=`<text x="58" y="238" font-size="11">${lo.toFixed(1)}</text><text x="531" y="238" text-anchor="end" font-size="11">${hi.toFixed(1)}</text>`;
 return '<svg viewBox="0 0 550 260" role="img" aria-label="實際次日報酬對模型預測值散佈圖">'+s+'</svg>';
}
const data=window.MARKET_DATA;
if(!data || !data.ranks?.length){
 get('notice').textContent='尚無結果。請先執行 Python 資料流程產生 docs/data.js。';
}else{
 const demo=data.mode==='demo', leader=data.ranks[0]; let active=0;
 get('notice').classList.toggle('demo',demo);
 get('notice').textContent=demo?'展示模式：以下全為程式產生的模擬資料，不是台股行情或股票名單。':(data.mode==='exchange'?'官方歷史行情':(data.sourceLabel||'自備 CSV'))+'　｜　截至 '+data.asof+' 收盤　｜　不是即時或買進建議';
 const clean=data.quality['清理後列數'];
 get('kpis').innerHTML=card('已排出族群',data.ranks.length,'樣本股票池')+card('最新日有效股票',data.quality['最新日有足夠資料的股票']+'/'+data.stocks,'特徵齊全才排名')+card('清理後行情',money(clean),data.start+' ～ '+data.asof);
 get('rank-note').textContent=leader.mean<0?'目前所有入榜族群預估皆為負，第一名只是相對較強。':'排名較高代表模型預估相對較強，不保證上漲。';
 const bound=Math.max(.001,...data.ranks.map(g=>Math.abs(g.mean)));
 function render(){
  get('groups').innerHTML=data.ranks.map((g,i)=>'<button type="button" class="group" data-index="'+i+'" aria-pressed="'+(i===active)+'"><span>'+esc(g.group)+' · '+g.n+' 檔</span><strong>'+pct(g.mean)+'</strong><span class="bar" aria-hidden="true"><i class="'+(g.mean<0?'neg':'pos')+'" style="width:'+(Math.abs(g.mean)/bound*100)+'%"></i></span></button>').join('');
  const g=data.ranks[active],limit=get('limit').value;
  get('list-title').textContent=g.group+'｜成分股排名';
  get('stocks').innerHTML=g.stocks.slice(0,limit==='all'?g.stocks.length:Number(limit)).map((s,i)=>'<tr><td>'+(i+1)+'</td><td><strong>'+esc(s.symbol)+'</strong> '+esc(s.name)+'</td><td>'+pct(s.pred)+'</td><td>'+esc(s.reason)+'</td></tr>').join('');
 }
 get('groups').addEventListener('click',e=>{
    const b=e.target.closest('button[data-index]'); if(!b)return;
    active=Number(b.dataset.index);render();get('groups').querySelector('[data-index="'+active+'"]').focus();
 });
 get('limit').addEventListener('change',render);render();
 get('quality').innerHTML=Object.entries(data.quality).map(([k,v])=>'<div class="quality-item"><span>'+esc(k)+'</span><strong>'+money(v)+'</strong></div>').join('');
 get('heat').innerHTML='<table class="heat"><thead><tr><th scope="col">特徵</th>'+data.labels.map((l,i)=>'<th scope="col" title="'+esc(l)+'">'+(i+1)+'</th>').join('')+'</tr></thead><tbody>'+data.corr.map((line,i)=>'<tr><th scope="row">'+(i+1)+'. '+esc(data.labels[i])+'</th>'+line.map(v=>'<td style="background:'+(v<0?'rgba(199,105,89,':'rgba(32,159,126,')+(0.06+.26*Math.abs(v))+')">'+v.toFixed(2)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
 const m=data.metrics;
 get('metrics').innerHTML=card('模型平均絕對誤差',m.mae.toFixed(2)+' 個百分點','零報酬基準 '+m.zero.toFixed(2)+' 個百分點')+card('模型前 3 日均報酬',rate(m.model),'5 日動能前 3 '+rate(m.momentum))+card('歷史測試',m.days+' 日','自 '+data.split+' 起');
 get('curve').innerHTML=plotCurve(data.curve);get('dots').innerHTML=plotDots(data.dots);
}
