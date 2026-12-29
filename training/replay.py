"""Generate a standalone synchronized player directly from recorded G1 trajectories."""
import argparse
import base64
import csv
import json
from pathlib import Path
import numpy as np


def pack(path):
    with np.load(path, allow_pickle=False) as t:
        p = np.rint(t['points'] * 1000)
        if p.shape[1:] != (19, 3) or np.abs(p).max() > 32767:
            raise ValueError(f'Unexpected geometry {path}')
        return dict(x=base64.b64encode(p.astype('<i2').tobytes()).decode('ascii'),
                    t=np.rint(t['time']*1000).astype(int).tolist(),
                    a=np.round(np.rad2deg(t['tilt_rad']), 2).tolist(),
                    s=np.round(1000*np.cumsum(t['slip_m']), 2).tolist(),
                    feet=(t['contact'] @ np.array([1, 2])).tolist(),
                    push_flags=t['pushed'].astype(int).tolist())


def build(folder):
    folder = Path(folder)
    with (folder/'episodes.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    trials = {}
    for r in rows:
        key = (r['gravity'], r['seed'])
        trials.setdefault(key, {})[r['policy']] = dict(**r, **pack(folder/r['trace']))
    if not trials or not all(set(v)=={'fixed', 'initial', 'trained'} for v in trials.values()):
        raise ValueError('Expected three matched policies for every scenario')
    data = json.dumps(list(trials.values()), ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    (folder/'replay.html').write_text(PAGE.replace('__DATA__',data), encoding='utf8')


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 · 站立与受扰恢复</title>
<style>
*{box-sizing:border-box}body{background:#091219;color:#ddeaf1;font:15px/1.65 "Microsoft YaHei UI",sans-serif;margin:auto;padding:3vw;max-width:1550px}
h1{font-size:clamp(21px,2.3vw,35px);font-weight:500;margin:8px 0 20px}small,.label{color:#93b4c7}
.label{letter-spacing:.21em;font:13px monospace;color:#7bdad0}a{color:#93daeb;text-decoration:none}
header,.panel,.stats{display:flex;gap:14px;align-items:center;flex-wrap:wrap}header,.stats{justify-content:space-between}
select,button{color:#d8eff6;background:#122634;border:1px solid #345266;border-radius:4px;padding:9px 14px;max-width:100%;font:inherit}
button{cursor:pointer}button:hover{background:#21435a}input{accent-color:#8fe3db;flex:1;min-width:150px}
#cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px;margin:18px auto}
article{padding:16px;background:#0d1e2a;border:1px solid #29404f;border-radius:7px}
canvas{width:100%;background:#09161f;border-radius:3px;margin:12px auto}
h2{font-size:18px;font-weight:500;margin:0}
#bar{background:#0e202d;padding:16px;border-radius:5px}
#time{font:17px monospace;color:#9fe6df}
#scenario{margin:15px auto;color:#adc5d5}.status{color:#94e4cd}.fall{color:#ff967a}
p{color:#95afc3;font-size:14px}#scenario strong{color:#ffc177;font-weight:400}
@media(max-width:900px){#cards{grid-template-columns:1fr}canvas{max-height:360px;object-fit:contain}article{padding:12px}}
</style>
<header><div class="label">ASTERIA / G1　·　P1.5</div><div><a href="episodes.csv">回合表 ↗</a>　<a href="report.md">评测说明 ↗</a></div></header>
<h1>同一扰动下，三种策略怎样保持站立</h1>
<div class="panel"><select id="trial" aria-label="选择重力和种子"></select><button id="fail">下一组跌倒样例</button></div>
<div id="scenario"></div>
<div id="cards"></div>
<div class="panel" id="bar"><button id="play">播放</button><button id="zero">复位</button><input type="range" aria-label="轨迹时间" id="slide" value="0" min="0" step="1"><span id="time"></span>
<select aria-label="速度" id="speed"><option value=".25">0.25 ×</option><option value=".5">0.5 ×</option><option value="1" selected>1 ×</option></select></div>
<p>图中显示 MuJoCo 记录的关节与足底位置，按毫米取整。左图为 X–Z 投影，右图为 Y–Z 投影。足端青色表示接触地面，横线为地面。每个控制步一帧，未插值。提前结束的回合停在最后一帧。回合结局和恢复耗时按完整记录统计。</p>
<script>
const trials=__DATA__;
const $=id=>document.getElementById(id), groups=['fixed','initial','trained'], labels=['固定站姿','初始网络','已训练'];
let data, times, scale, running=false, start=0, timer=0;
const fallen=t=>groups.some(k=>t[k].terminated==='True');
trials.forEach((t,i)=>{
  const r=t.fixed;let opt=document.createElement('option');opt.value=i;
  opt.textContent=r.gravity+' m/s²　'+(r.push==='True'?'受扰':'无扰')+'　种子 '+r.seed+(fallen(t)?'　· 有跌倒':'');
  $('trial').appendChild(opt)
});
function load(){
  stop();data=trials[+$('trial').value];const f=data.fixed;
  const dt=f.t[1]-f.t[0],onset=Number(f.scheduled_start)*dt;
  const when=t=>(t/1000).toFixed(2)+' s';
  $('scenario').innerHTML=f.push==='True'?('预定推力区间　<strong>'+when(onset)+' – '+when(onset+dt*Number(f.scheduled_steps))+
    '</strong>　·　冲量 '+(+f.impulse_ns).toFixed(2)+' N·s　·　方向 '+(Number(f.angle_rad)*180/Math.PI).toFixed(1)+'°（+X 转向 +Y）'):'无外部推力，初始姿态随机化';
  times=groups.map(k=>data[k].t).sort((a,b)=>b.length-a.length)[0];$('slide').max=times.length-1;$('slide').value=0;
  $('cards').innerHTML=groups.map((k,i)=>{
    const r=data[k],loss=r.terminated==='True';
    const raw=atob(r.x);r.pos=new Int16Array(Uint8Array.from(raw,c=>c.charCodeAt(0)).buffer);
    let rec=r.recovery_s?('确认恢复 '+Number(r.recovery_s).toFixed(2)+' s'):({unperturbed:'无扰',right_censored:'截止未恢复',fall_before_push:'受扰前跌倒',fall:'跌倒',not_exposed:'未受扰'})[r.recovery_status];
    return '<article><div class="stats"><h2>'+labels[i]+'</h2><span class="'+(loss?'fall':'status')+'">'+(loss?'跌倒':'存活')+'　'+Number(r.duration_s).toFixed(2)+' s</span></div>'+
     '<canvas width="770" height="560" id="v'+i+'"></canvas><div class="stats" id="d'+i+'"></div><div class="stats"><small>'+rec+'</small><a href="'+r.trace+'">轨迹 NPZ ↗</a></div></article>'
  }).join('');
  let span=625;
  for(const k of groups)for(let j=0;j<data[k].pos.length;j+=3){
    span=Math.max(span,Math.abs(data[k].pos[j]),Math.abs(data[k].pos[j+1]))
  }
  scale=Math.min(.302,174/span);draw()
}
function draw(){
  const fi=+$('slide').value;
  $('time').textContent=(times[fi]/1000).toFixed(2)+' / '+(times[times.length-1]/1000).toFixed(2)+' s';
  groups.forEach((k,i)=>{
    const d=data[k],frame=Math.min(fi,d.t.length-1),g=$('v'+i).getContext('2d');
    const active=d.push_flags[frame]&&fi===frame;
    const end=frame===d.t.length-1;
    $('d'+i).innerHTML='<span>倾角 '+d.a[frame].toFixed(1)+'°</span><span>累计足滑 '+d.s[frame].toFixed(1)+' mm</span>';
    g.clearRect(0,0,770,560);g.lineCap='round';g.lineJoin='round';
    const line=(a,b,c,w)=>{g.strokeStyle=c;g.lineWidth=w;g.beginPath();g.moveTo(...a);g.lineTo(...b);g.stroke()};
    for(let axis=0;axis<2;axis++){
      const xc=192+axis*386,yc=495;
      const z=scale;
      const p=j=>[xc+d.pos[57*frame+3*j+axis]*z,yc-d.pos[57*frame+3*j+2]*z];
      for(let j=0;j<7;j++)line([xc-177,yc-250*j*z],[xc+177,yc-250*j*z],j?'#1b3445':'#7296aa',j?1:2);
      line([xc,yc-1510*z],[xc,yc],'#294253',1);
      const col=end&&d.terminated==='True'?'#fb866b':active?'#ffbe71':'#c4deea';
      for(const pair of [[0,1],[1,14],[0,2],[2,3],[3,4],[0,5],[5,6],[6,7],[1,8],[8,9],[9,10],[1,11],[11,12],[12,13],[8,11]]){
          line(p(pair[0]),p(pair[1]),col, pair[1]===14?21:12)
      }
      for(let j=0;j<2;j++){
        let c=d.feet[frame]&(1<<j)?'#6eeac3':col;
        line(p(4+j*3),p(15+j*2),col,9);line(p(15+j*2),p(16+j*2),c,10)
      }
      for(let j=0;j<15;j++){g.fillStyle=j===14?col:'#648698';g.beginPath();g.arc(...p(j),j===14?20:7,0,2*Math.PI);g.fill()}
      g.fillStyle='#98b6c8';g.font='23px monospace';g.textAlign='center';g.fillText(axis?'Y–Z':'X–Z',xc,539);
    }
    g.font='23px sans-serif';g.textAlign='center';g.fillStyle=active?'#ffc67a':'#91afc3';
    g.fillText(end?'回合结束':active?'外力施加中':'仿真记录',385,33)
  })
}
function stop(){running=false;cancelAnimationFrame(timer);$('play').textContent='播放'}
function tick(t){
 if(!running)return;
 let tm=(t-start)*Number($('speed').value);
 let next=+$('slide').value;
 while(next<times.length-1&&times[next+1]<=tm)next++;
 if(next!==+$('slide').value){$('slide').value=next;draw()}
 if(next===times.length-1)stop();else timer=requestAnimationFrame(tick)
}
$('play').onclick=()=>{if(running)return stop();
 if(+$('slide').value===times.length-1){$('slide').value=0;draw()}
 running=true;$('play').textContent='暂停';start=performance.now()-times[+$('slide').value]/Number($('speed').value);timer=requestAnimationFrame(tick)};
$('slide').oninput=()=>{stop();draw()};$('speed').onchange=stop;
$('trial').onchange=load;$('zero').onclick=()=>{stop();$('slide').value=0;draw()};
$('fail').disabled=!trials.some(fallen);
$('fail').onclick=()=>{for(let n=1;n<=trials.length;n++){
 const j=(+$('trial').value+n)%trials.length;
 if(fallen(trials[j])){$('trial').value=j;load();return}
}};
load();
</script></html>"""


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--eval', type=Path, required=True)
    build(cli.parse_args().eval)
