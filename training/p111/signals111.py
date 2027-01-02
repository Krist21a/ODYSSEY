"""Foot-relative, left-right symmetric state for a ten-action cost-to-go student."""
from core111 import *
@lru_cache(maxsize=1)
def feet_ids():
    m=nominal().model
    return [m.body(side+'_ankle_roll_link').id for side in ('left','right')]
def sense(c,e,v,w,cue,age):
    q=e.data.qpos;u=e.data.qvel
    a,b,l,d=q[3:7];th=math.atan2(2*(a*d+b*l),1.-2*(l*l+d*d))
    cx=math.cos(th);sy=math.sin(th)
    o=c.tracker
    jx=o.jx*cx+o.jy*sy; jy=o.jy*cx-o.jx*sy
    flip=1 if jy>=0 else -1
    def axes(x,y):return (x*cx+y*sy,flip*(y*cx-x*sy))
    # Reconstruct body kinematics from this same observation, no contact or force input.
    kin=nominal();m=kin.model;z=kin.data
    z.qpos[:]=q;z.qvel[:]=u
    mj.mj_kinematics(m,z);mj.mj_comPos(m,z);mj.mj_comVel(m,z);mj.mj_subtreeVel(m,z)
    pos=z.subtree_com[1];speed=z.subtree_linvel[1]
    vx,vy=axes(*speed[:2])
    px,py=axes(*u[:2])
    swing=math.cos(c.phase)*flip;front=math.sin(c.phase)*flip
    tilt=2*(a*l-b*d);side=-2*(a*b+l*d)*flip
    dir_x=2*(a*l-b*d)+.04*u[4];dir_y=side-.04*u[3]*flip
    age2=float(age!=6)
    br=c.guard.root.base
    ex,ey=axes(br.rx-q[0],br.ry-q[1])
    out=[jx,abs(jy),swing,front,swing*front,swing*swing,age2,float(v==0),v-c.pace.vcmd,
         tilt,side,dir_x,dir_y,vx-v,vy,px-v,py,ex,ey,flip*w,flip*u[5],
         (vx-v)*jx,vy*abs(jy),swing*abs(jy),front*abs(jy),swing*jx,front*jx,
         abs(jy)*float(v==0),q[2],u[2],c.pace.base.a,c.pace.stress,c.guard.gate]
    for slot in (0,1):
        leg=slot if flip>0 else 1-slot
        foot=z.xpos[feet_ids()[leg]]
        x,y=axes(*(pos[:2]-foot[:2]))
        out.extend([x,y,foot[2],x+.255*(vx-v),y+.255*vy,q[10+6*leg],u[9+6*leg]])
    return np.asarray(out,dtype=np.float64)
