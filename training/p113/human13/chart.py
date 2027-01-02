"""Plot the measured cycles, keeping their raw phase and amplitude."""
import json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
def draw(info):
    colors=['#242d41','#ba550c','#4774d9','#088273']
    labels=['CMU 08_04','P1.11','P1.12','P1.13']
    curves=[s['wave'] for s in info.values()]
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720"><rect width="1280" height="720" fill="#fafbfd"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#19273f">']
    def text(x,y,t,sz=18,c='#354560',w=400,anc='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}" font-weight="{w}" text-anchor="{anc}">{t}</text>')
    def line(x,y,a,b,c='#dbe1ec'):
        out.append(f'<path d="M{x} {y} L{a} {b}" stroke="{c}"/>')
    text(52,62,'从左脚到右脚，骨盆如何横移？',34,'#17243c',700)
    text(52,100,'以两踝中点为原点，向左为正。每条曲线都保留实测幅度，纵轴按各自腿长归一化。',19)
    left,right=106,842
    top,mid,btm=200,375,550
    maximum=math.ceil(max(abs(v)*100 for a in curves for v in a)/2)*2
    text(52,163,'横移量（占腿长的 %）',18,'#576b80')
    for j in range(-2,3):
        y=mid-j*87.5
        line(left,y,right,y,'#b8c8d7' if j==0 else '#e1e6ee')
        text(left-18,y+6,str(int(j*maximum/2)),16,anc='end')
    for i,name in enumerate(('0','25','50','75','100')):
        x=left+(right-left)*i/4
        line(x,top,x,btm)
        text(x,btm+31,name+'%',16,anc='middle')
        if i in (1,3):text(x,btm+62,'左踝最前' if i==1 else '右踝最前',17,'#576b80',600,'middle')
    for j in [0,3,2,1]:
        points=' '.join(f'{left+(right-left)*i/512:.2f},{mid-175*a*100/maximum:.2f}' for i,a in enumerate(curves[j]+curves[j][:1]))
        dash=['','4 12','11 5',''][j]
        sw=[4,2.8,2.8,5.5][j]
        out.append(f'<polyline points="{points}" stroke="{colors[j]}" fill="none" stroke-width="{sw}" stroke-dasharray="{dash or "none"}" stroke-linejoin="round"/>')
    text(894,164,'速度与骨盆横移',21,'#17243c',650)
    for j,s in enumerate(info.values()):
        y=213+j*94
        v=s['metrics']
        text(894,y,labels[j],21,colors[j],700)
        text(894,y+30,f"{v['net_speed_mps']:.2f} m/s    峰峰值 {v['transfer_pp_L']*100:.2f}% 腿长",17)
        text(894,y+55,f"第一谐波峰相位 {v['lateral_peak_phase']*100:.1f}%",16,'#637793')
    line(53,643,1225,643)
    text(52,683,'真人 2 个周期，G1 每版 10 条直行路线。曲线对路线取均值，右栏列中位数。实线为真人与 P1.13，虚线为 P1.11、P1.12。',17)
    out.append('</g></svg>')
    (HERE/'lateral.svg').write_text('\n'.join(out),encoding='utf8')
if __name__=='__main__':draw(json.loads((HERE/'gait.json').read_text(encoding='utf8'))['summary'])
