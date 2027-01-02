from pathlib import Path
import sys,json,math,hashlib
import numpy as np
F=Path(__file__).resolve().parent
T=F.parents[1]/'training'
W,H=1920,804
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,d):Path(p).write_text(json.dumps(d,indent=1,ensure_ascii=False,default=lambda v:v.tolist()),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cam(i,px=None):
    if i<80:
        u=i/80;cx=-6.35+u*1.32 if px is None else px
        eye=(cx+.54-.33*u,-1.48,.128+.085*u);look=(cx+.08,0,.106+.033*u);lens=42.
    elif i<190:
        u=(i-80)/110
        eye=(-1.45+1.74*u,-8.55-3.55*u,.83+.13*u);look=(-1.94,.7,1.36+1.36*u);lens=22.5-4.5*u
    elif i<310:
        u=(i-190)/120
        eye=(-3.52+1.87*u,-2.98+.93*u,1.04+.115*u);look=(-1.39+1.17*u,.06,.73+.09*u);lens=28.+1.*u
    elif i<377:
        u=(i-310)/67
        eye=(-1.41+.35*u,-1.47+.16*u,1.22+.082*u);look=(-.112+.021*u,.004,.958+.07*u);lens=40.+4.*u
    elif i<431:
        u=(i-377)/54
        eye=(-.54+.13*u,-.482-.008*u,1.092+.058*u);look=(.013+.025*u,-.028,1.077+.042*u);lens=51.+3.*u
    elif i<545:
        u=(i-431)/120
        eye=(-.489+.105*u,-.463-.035*u,1.132-.118*u);look=(.048+.025*u,-.012,1.004-.064*u);lens=41.+5.*u
    elif i<585:
        u=(i-545)/40
        eye=(-.675-.19*u,-.204-.146*u,1.386+.032*u);look=(-.025,.009,1.415-.05*u);lens=32.6-1.45*u
    elif i<630:
        u=(i-585)/45
        eye=(-1.34+.5*u,-2.27-1.92*u,.98-.30*u);look=(-.11+.37*u,.07,.97-.23*u);lens=34.-8.*u
    else:
        u=min(1.,(i-630)/86);u=1-(1-u)**2
        eye=(.1+1.15*u,-7.05-5.23*u,.76+.79*u);look=(-.18,1.2,1.62+.71*u);lens=24.5-4.*u
    return dict(eye=eye,look=look,lens=lens,vfov=math.degrees(2*math.atan(36*H/(2*lens*W))))
if __name__=='__main__':
    import mujoco as mj
    sys.path.insert(0,str(T))
    from p116.cabinet import build
    plan=read(T/'p20/film/plan.json')
    m=build(x=0,y=0);d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,m.key('stand').id);mj.mj_forward(m,d)
    pose=[]
    for name,_,_,_,delta in plan['links']:
        k=m.body(name).id;pose.append(np.r_[d.xpos[k]+d.xmat[k].reshape(3,3)@delta,d.xquat[k]])
    for g in plan['scene']:
        k=m.geom(g['name']).id;quat=np.empty(4);mj.mju_mat2Quat(quat,d.geom_xmat[k]);pose.append(np.r_[d.geom_xpos[k],quat])
    save(F/'layout.json',dict(links=plan['links'],scene=plan['scene'],origin=[-.8,9.2,.0012],cabinet=[0,0,0],power_frame=531,stand=pose))
