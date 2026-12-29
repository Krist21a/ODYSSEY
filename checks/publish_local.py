"""Build the two local readers. Needs Python-Markdown only for plan.html. No network."""
import csv
import json
import os
import re
from pathlib import Path
import markdown

os.chdir(Path(__file__).resolve().parents[1])
def read(name):return Path(name).read_text(encoding='utf-8')
def write(name,s):Path(name).write_text(s,encoding='utf-8')

data=json.loads(read('p1/validation.json'))
html=read('checks/portal.html.in')
tests=[]
for record in data['tests']:
    g=record['gravity']
    imp=record['impulse_Ns']
    label='静立' if record['mode']=='stand' else ('低重力动作' if g<5 else ('水平扰动' if imp else '标准动作'))
    row=[label, f'{g:.2f}',f'{imp:+d}' if imp else '0',f"{record['max_tilt_deg']:.3f}",
        f"{record['max_ankle_xy_drift_mm']:.3f}",f"{100*record['max_torque_utilization']:.2f}%",
        f"{record['terminal_base_drift_mm']:.3f}",'通过' if record['pass'] else '未通过']
    tests.append('<tr>'+''.join('<td>'+v+'</td>' for v in row)+'</tr>')
pictures=[]
for n,title,lens,size in [('Cargo03','交接位','34','3840'),('Optics','双目面罩','73','2560'),
                          ('Asteria','货运舱全景','26','3200'),('Inspection','检查动作','49','2560'),
                          ('Readiness','双臂待命','36','2560'),('FirstLight','地球晨光','49','3840')]:
    pictures.append(f'<figure><a href="media/{n}.png"><img src="media/{n}.png" loading="lazy" width="{size}" height="{int(size)*9//16}" style="height:auto" alt="{title}"><figcaption>{title}　/　{lens} mm　·　{size} px</figcaption></a></figure>')
samples=[]
with Path('p1/telemetry.csv').open(encoding='utf-8') as f:
    reader=csv.reader(f);next(reader)
    for i,row in enumerate(reader):
        if i%20==0:
            assert abs(float(row[0])-len(samples)/25)<1e-8
            samples.append([round(float(row[j]),6) for j in (4,5,2,1,3)])
assert len(samples)==251
html=html.replace('@@DATA@@',json.dumps(samples,separators=(',',':'))).replace('@@ROWS@@',''.join(tests)).replace('@@GALLERY@@','\n'.join(pictures))
assert '@@' not in html
write('index.html',html)
doc=markdown.markdown(read('p0/plan.md'), extensions=['tables'])
headings=re.findall('<h2>(.*?)</h2>',doc)
assert len(headings)==9
nav=''
for i,h in enumerate(headings,1):
    doc=doc.replace(f'<h2>{h}</h2>',f'<h2 id="s{i}">{h}</h2>')
    nav+=f'<a href="#s{i}">{h}</a>'
doc=doc.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
doc=doc.replace('</h1>','</h1><img src="../media/Cargo03.png" alt="ASTERIA 货运舱与 ODY-01">')
tpl="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ODYSSEY　·　P0 研究计划</title>
<style>
*{box-sizing:border-box}body{font:16px/1.9 'Segoe UI','Microsoft YaHei UI',sans-serif;margin:0;background:#f9f9f7;color:#192837}
a{color:#166279;text-underline-offset:4px;text-decoration-thickness:1px}header{background:#101b26;color:white;padding:18px 5%;display:flex;justify-content:space-between;gap:18px;flex-wrap:wrap;letter-spacing:.09em;font-size:14px}header a{color:#d9e6ef}
main{display:grid;grid-template-columns:222px minmax(0,1fr);gap:4vw;width:91%;max-width:1370px;margin:40px auto 110px}
nav{position:sticky;top:25px;align-self:start;display:grid;font-size:13px;line-height:1.65;gap:6px}
nav a{display:block;text-decoration:none;padding:6px 0;border-bottom:1px solid #d6dfe1}
a:hover{color:#c85118}h1{font-weight:700;line-height:1.3;font-size:clamp(26px,3vw,44px);margin:0 0 30px;letter-spacing:-.03em}
h2{font-size:clamp(21px,2vw,28px);margin:54px 0 10px;border-top:1px solid #c7d1d4;padding:24px 0 0;line-height:1.5;scroll-margin:14px}
strong{color:#0c4960}img{width:100%;aspect-ratio:16/9;display:block;margin:0 0 28px}
.scroll{width:100%;overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.75;margin:8px 0 16px;text-align:left}
td,th{vertical-align:top;padding:12px 15px;border-bottom:1px solid #dae0e1}th{background:#192e40;color:white;white-space:nowrap}
td:first-child{font-weight:600;min-width:106px;max-width:207px}tr:nth-child(even){background:#edf2f3}
@media(max-width:930px){main{display:block;margin-top:26px}nav{display:none}table{min-width:620px}}
@media print{@page{size:A4;margin:17mm}header,nav{display:none}body{font-size:10pt;background:white}main{display:block;width:100%;margin:0}h1,h2{break-after:avoid}h2{margin-top:20px;padding-top:12px;font-size:15pt}table{font-size:9pt;min-width:0}td,th{padding:5px}th{color:black;border-top:1px solid #192e40}tr,img{break-inside:avoid}.scroll{overflow:visible}a{color:inherit}}
</style></head><body><header><a href="../index.html">← ODYSSEY　/　原型与镜头</a><a href="protocol.csv">实验矩阵 CSV</a></header><main><nav>@@NAV@@</nav><article>@@BODY@@</article></main></body></html>"""
write('p0/plan.html',tpl.replace('@@NAV@@',nav).replace('@@BODY@@',doc))
print('Saved locally',len(samples),'samples',len(tests),'tests',len(pictures),'stills',len(headings),'sections',doc.count('<table>'),'tables')
