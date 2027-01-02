"""One dot per paired trial. Requires Windows Microsoft YaHei, Pillow, NumPy."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
D=Path(__file__).resolve().parent/'holdout'
A=json.loads((D/'trials.json').read_text('utf8'))
groups=[[r for r in A if r['tag']==k] for k in ('P20','P201','release')]
assert all(len(g)==16 for g in groups)
S=2
im=Image.new('RGB',(1700*S,1096*S),'#0d1721')
d=ImageDraw.Draw(im)
ink='#f5f6f7';muted='#a8bcc9';match=['#c4cfda','#e9af68','#68e9c8']
@lru_cache(None)
def font(sz,bold):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',sz*S)
def txt(x,y,t,sz=20,fill=ink,bold=False,anchor='lm'):
    d.text((x*S,y*S),t,font=font(sz,bold),fill=fill,anchor=anchor)
def line(a,b,c,width=1):
    d.line(tuple(S*i for i in (*a,*b)),fill=c,width=width*S)
def rect(x,y,w,h,c,r=0):
    d.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S),r*S,fill=c)
def dot(x,y,r,c):
    d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c)
txt(58,52,'ASTERIA    /    FIRST LIGHT     +     P2.0.2',21,match[2],True)
txt(58,113,'最后一步落地后，G1 还要调整几次？',41,ink,True)
txt(58,174,'同一批 16 个留出场景，三版均完成复电。每个圆点代表一个回合，白色竖线为中位数。',24,muted)
txt(1640,55,'MUJOCO     /     500 Hz',20,muted,False,'rm')
def panel(i,k,title,desc,unit,precision):
    x=53+(i%2)*815;y=220+(i//2)*365
    rect(x,y,780,340,'#142430',15)
    txt(x+28,y+39,title,27,ink,True)
    txt(x+28,y+82,desc,19,muted)
    vals=np.array([[r[k] for r in g] for g in groups])
    mx=float(vals.max())
    step=next(v for v in [.1,.2,.3,.4,.5,.6,.7,.8,.9,1,1.5,2,3,4,5,10,20,30,40,50,60,75,100] if 4*v>=mx)
    if k=='readjust':step=max(1,int(np.ceil(mx/4)))
    xmax=4*step
    X=lambda v:x+147+v/xmax*478
    for j in range(5):
        xx=X(j*step);line((xx,y+112),(xx,y+276),'#34505e')
        txt(xx,y+305,f'{j*step:g}',17,muted,anchor='mm')
    txt(x+742,y+305,unit,17,muted,False,'rm')
    for j,v in enumerate(vals):
        ym=y+135+58*j
        txt(x+28,ym,['P2.0','P2.0.1','P2.0.2'][j],21,match[j],True)
        line((X(0),ym),(X(xmax),ym),'#294251')
        # Small horizontal jitter is used only to separate coincident integer values.
        if k=='readjust':
            for g in np.unique(v):
                n=int((v==g).sum())
                for z in range(n):
                    dot(X(g)+((z//5)-(int((n-1)/5))/2)*11,ym+((z%5)-(min(n-z//5*5,5)-1)/2)*9,3.7,match[j])
        else:
            for u,jj in zip(v,np.random.default_rng(77+j).permutation(16)):
                dot(X(u),ym+(jj-7.5)*2.2,3.8,match[j])
        med=np.median(v);xm=X(med)
        line((xm,ym-23),(xm,ym+23),ink,2)
        txt(x+742,ym,f'{med:.{precision}f}',25,ink,True,'rm')
panel(0,'readjust','再卸载次数','末次有效前进后，单脚低于体重 2% 持续至少 80 ms','次',0)
panel(1,'residual_py_rms','横向动量 RMS','落地后 1 秒，数值越低表示侧向运动越小','kg·m/s',2)
panel(2,'balance_lag_s','进入稳定双支撑的时间','从停车指令至连续 400 ms 稳定承重的起点','秒',2)
panel(3,'slip_mm','全程足滑代理','接触球心的水平位移，包含滚动和微滑','毫米',1)
txt(57,997,'P2.0.2 有 13 例在停车指令后一步收稳，1 例已落定，2 例左脚再次卸载。',23,ink,True)
txt(57,1045,'有效前进要求该脚净前移至少 6 cm。三版的接触分割与时间窗相同，未使用真人地面力。',20,muted)
im=im.resize((1700,1096),Image.Resampling.LANCZOS);im.save(D/'outcomes.png')
im.thumbnail((850,548));im.save(D/'preview.png')
