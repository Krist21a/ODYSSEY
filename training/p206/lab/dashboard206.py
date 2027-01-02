"""Self-contained SVG plot of paired gait deltas; no network or external assets."""
if __package__:
    from .report206 import FIELDS,read,O
else:
    from report206 import FIELDS,read,O
import json

KEYS=['cruise_speed','cruise_cm','cadence_spm','ss_ms','p10_gap_cm','short18','readjust','before_gate','extra_lat_cm','sway_cm','reverse_cm','max_recoil_cm','material_mm_m','slip_mm','cruise_material_mm_m','com_stop_jerk_rms','balance_lag_s','resway_cm','cop_advance_cm','ankle_ratio','arm_span_ratio','entry_gap_cm','lever_peak_N','position_cm','step_control_ms_p99']


def build(folder):
    rows=read(folder/'trials.json')
    pairs={k:{r['seed']:{n:r.get(n) for n in KEYS} for r in rows if r['tag']==k and 2166100<=r['seed']<=2166115} for k in ['P205','plan','imit','P206']}
    assert all(len(z)==16 for z in pairs.values())
    cfg=dict(rows=pairs,names={k:FIELDS[k] for k in KEYS})
    (folder/'paired.html').write_text(TEMPLATE.replace('/*DATA*/',json.dumps(cfg,ensure_ascii=False,allow_nan=False)),encoding='utf8')


TEMPLATE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 · 16 个场景的配对实测</title>
<style>
:root{background:#edf0f3;color:#142d42;font-family:"Segoe UI","Microsoft YaHei",sans-serif;font-size:15px}main{max-width:1080px;margin:3vw auto;padding:3vw;background:white;box-shadow:0px 15px 48px #21334512}
small{color:#627684;letter-spacing:2px}h1{font-size:clamp(24px,3.3vw,40px);font-weight:600;line-height:1.25;margin:14px 0}p{line-height:1.7;color:#4b6271}
fieldset{border:0;padding:8px 0;display:flex;gap:14px;align-items:center;flex-wrap:wrap}select{border-radius:4px;border:1px solid #b5c6ce;padding:8px;font:inherit;color:inherit;background:white}
input{accent-color:#087c77}strong{font-size:1.25rem;font-weight:600}#stats{margin:17px 0 9px;display:flex;flex-wrap:wrap;gap:10px 40px;color:#123d57}#stats div{display:grid;gap:4px}
svg{width:100%;display:block}svg text{font-family:inherit;font-size:15px;font-variant-numeric:tabular-nums}
hr{border:0;border-top:1px solid #d9e1e6}a{color:#087c77;text-underline-offset:3px}
</style><main><small>ODYSSEY　/　G1　/　P2.0.6</small><h1>同一初态下，步态变了多少？</h1>
<p>每行是一组独立场景。中心线表示 P2.0.6 与所选旧版相同。点向右为数值增加，向左为减少。横轴仅反映差值大小，颜色区分方向。</p>
<fieldset><select id="metric" aria-label="指标"></select><select id="version" aria-label="对照版本"><option value="P205">基线 P2.0.5</option><option value="plan">落脚规划</option><option value="imit">动捕模仿</option></select><label><input id="matched" type="checkbox">仅速度匹配的配对</label></fieldset>
<div id="stats"></div><hr>
<svg viewBox="0 0 1000 630" role="img" aria-label="同种子新版本相对 P2.0.3 的指标差值"></svg>
<hr><p>速度匹配要求同场景的实测巡航前速差不超过 0.015 m/s。差值均值由有效配对逐一相减后求平均，按实测速度筛选可能改变样本组成。悬停圆点可看该对速度。</p>
<a href="report.md">返回完整复核报告</a>　<a href="paired.csv">全部配对区间</a>　<a href="trials.csv">逐回合结果</a></main>
<script>
const cfg=/*DATA*/, $=id=>document.getElementById(id), metric=$("metric"), version=$("version"), matched=$("matched");
for(const [k,v] of Object.entries(cfg.names)) metric.add(new Option(v,k));
metric.value='cruise_cm';
function draw(){
 const tag=version.value, key=metric.value, pairs=[], fmt=x=>x.toFixed(3), signed=x=>(x>0?'+':'')+fmt(x);
 for(const [seed,old] of Object.entries(cfg.rows[tag])){
   const neo=cfg.rows.P206[seed];
   if(old[key]==null||neo[key]==null||matched.checked&&Math.abs(neo.cruise_speed-old.cruise_speed)>.015)continue;
   pairs.push({seed,a:old[key],b:neo[key],d:neo[key]-old[key],v:[old.cruise_speed,neo.cruise_speed]})
 }
 const n=pairs.length, avg=k=>n?pairs.reduce((s,p)=>s+p[k],0)/n:0, cap=Math.max(.001,...pairs.map(p=>Math.abs(p.d)))*1.08;
 $("stats").innerHTML=[['有效场景',n+' / 16'],['旧版均值',n?fmt(avg('a')):'—'],['P2.0.6 均值',n?fmt(avg('b')):'—'],['配对差均值',n?signed(avg('d')):'—']].map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('');
 const text=(x,y,s,fill='#29465d',anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="'+fill+'">'+s+'</text>';
 let g=text(60,25,'场景种子')+text(192,25,'旧版')+text(304,25,'P2.0.6')+text(637,25,'差值')+text(940,25,'新减旧');
 for(let j=-2;j<=2;j++){
   const x=637+j*119;
   g+='<path d="M'+x+',45V600" stroke="'+(j===0?'#7a93a4':'#e5eaed')+'"/>'+text(x,622,signed(cap*j/2),'#6d8190')
 }
 pairs.forEach((p,i)=>{
   const y=57+i*35,x=637+238*p.d/cap, c=p.d>0?'#b95016':'#007e78';
   g+=text(60,y+5,p.seed)+text(220,y+5,fmt(p.a),'#607786','end')+text(335,y+5,fmt(p.b),'#224159','end')+
       '<path d="M637,'+y+'H'+x+'" stroke="'+c+'" stroke-width="2.5"/><circle cx="'+x+'" cy="'+y+'" r="6" fill="'+c+'"><title>'+p.seed+' · '+p.v.map(fmt).join(' → ')+' m/s</title></circle>'+text(972,y+5,signed(p.d),c,'end')
 });
 if(!n)g+=text(500,290,'没有满足筛选条件的配对');
 document.querySelector('svg').innerHTML=g;
}
for(const e of [metric,version,matched])e.onchange=draw;draw();
</script></html>"""
if __name__=='__main__':build(O/'holdout')
