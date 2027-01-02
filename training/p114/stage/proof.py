"""Create a portable alignment proof using unmodified full-resolution renders from both engines."""
from pathlib import Path
import base64,hashlib,json
from PIL import Image
B=Path(__file__).resolve().parents[1]
doc="""<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ASTERIA · 同帧核对</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#080c10;color:#e3ebf1;font:15px/1.6 'Segoe UI','Microsoft YaHei',sans-serif;font-weight:400}
main{margin:auto;width:min(95%,1510px);padding:3.8vh 0 20px}header,nav,footer,.captions{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
header{margin:0 0 2.8vh}h1{font:300 clamp(22px,2.5vw,38px)/1.2 'Segoe UI Light',Arial,sans-serif;letter-spacing:.34em;margin:0}
small{font-size:12px;letter-spacing:.1em;color:#97acbc}nav{margin:0 0 16px}nav section{display:flex;gap:8px;flex-wrap:wrap}
figure{margin:0;--split:46%;position:relative;aspect-ratio:1920/804;overflow:hidden;background:black}img,.rule,input{position:absolute;inset:0;width:100%;height:100%;margin:0}img{user-select:none;pointer-events:none}
#right{clip-path:inset(0 0 0 var(--split))}.rule{top:0;left:var(--split);width:2px;transform:translateX(-1px);background:#fff;box-shadow:0 0 10px 1px #8acfff70}
input{cursor:ew-resize;opacity:0;appearance:none;touch-action:none}input::-webkit-slider-thumb{appearance:none;width:1px;height:100%}
input::-moz-range-thumb{width:1px;height:100%}figure:focus-within{outline:1px solid #e7af71;outline-offset:4px}
button,a{appearance:none;color:inherit;background:none;border:1px solid #36434c;padding:8px 15px;border-radius:2px;cursor:pointer;font:inherit;text-decoration:none}
button span{font:12px ui-monospace,Consolas,monospace;margin-left:12px;color:#95adbb}button[aria-pressed=true],button:hover,a:hover{border-color:#cb9965;color:#f1c69c;background:#30231773}
footer{border-top:1px solid #30404a;padding-top:18px;margin-top:25px;color:#a1b2be}footer p{margin:0;max-width:80ch}
.captions{margin:11px 0;color:#94aab9;letter-spacing:.12em;font-size:13px}#info{font-size:15px;color:#dee7eb}output{font-variant-numeric:tabular-nums;color:#e8b986}
@media(max-width:760px){button,a{padding:6px 9px;font-size:13px}button span{display:block;margin:1px 0 0}small{letter-spacing:.03em}.captions{font-size:11px}#info{order:3;width:100%}footer{font-size:13px}}
</style><main>
<header><h1>ASTERIA</h1><small>最后的值班者　 /　P1.14　·　同帧核对</small></header>
<nav aria-label="镜头选择"><section id="shots"></section><section><button id="mix" aria-pressed="false">叠化核对</button><button id="reset">居中</button></section></nav>
<figure><img id="left" alt="Blender 遗迹场景"><img id="right" alt="MuJoCo 动力学回放"><div class="rule"></div><input id="split" aria-label="拖动扫线" type="range" min="0" max="1920" value="876" step="1"></figure>
<div class="captions"><span>BLENDER</span><span id="info" aria-live="polite"></span><span>MuJoCo</span></div>
<footer><p>左右拖动画面，或选中画面后用方向键移动白线。两侧使用同一条 P1.13 轨迹、同一时刻和同一机位。外力在 13.10 秒开始，右脚在 13.30 秒落地，落点较无推对照沿推力方向多出 10.51 厘米。</p><a href="../post/ASTERIA_LastShift.mp4">播放正片　↗</a></footer>
</main><script>
'use strict';
const shots=__SHOTS__, q=s=>document.querySelector(s), fig=q('figure'), ctl=q('#split'), mix=q('#mix'), right=q('#right');
function display(){
 const x=Number(ctl.value)/1920, both=mix.getAttribute('aria-pressed')==='true';
 fig.style.setProperty('--split',both?'0%':(x*100)+'%');
 right.style.opacity=both?1-x:1;
 q('.rule').hidden=both;
 ctl.setAttribute('aria-label',both?'调节两幅图的混合比例':'拖动扫线');
}
function choose(i){
 const s=shots[i]; q('#left').src=s.cin; right.src=s.raw;
 document.querySelectorAll('#shots button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 q('#info').textContent=s.time+' s　·　帧 '+s.f+'　·　仿真 '+s.sim+' s';
 ctl.value=s.x;display();
}
shots.forEach((s,i)=>{const b=document.createElement('button');b.innerHTML=s.name+'<span>'+s.time+' s</span>';b.onclick=()=>choose(i);q('#shots').append(b)});
ctl.oninput=display;mix.onclick=()=>{const on=mix.getAttribute('aria-pressed')==='true';mix.setAttribute('aria-pressed',!on);ctl.value=960;mix.textContent=on?'叠化核对':'切回扫线';display()};
q('#reset').onclick=()=>{ctl.value=960;display()};choose(1);
</script></html>"""
def make():
    frames=[];manifest=[]
    for i,name,x in [(309,'受推前',860),(332,'右脚着地前',888),(419,'恢复后',985)]:
        row=dict(f=i,time=f'{i/25:.2f}',sim=f'{(i-275)/25:.2f}',name=name,x=x)
        for label,base in [('cin','shot/preview'),('raw','source/raw')]:
            path=B/base/f'{i:04d}.png'
            with Image.open(path) as pic:assert pic.size==(1920,804)
            data=path.read_bytes()
            manifest.append(dict(frame=i,pass_name=label,sha256=hashlib.sha256(data).hexdigest()))
            row[label]='data:image/png;base64,'+base64.b64encode(data).decode('ascii')
        frames.append(row)
    page=B/'shot/compare.html'
    page.write_text(doc.replace('__SHOTS__',json.dumps(frames,ensure_ascii=False)),encoding='utf8')
    (B/'shot/compare.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('Registered frames',len(frames),page.stat().st_size,flush=True)
if __name__=='__main__':make()
