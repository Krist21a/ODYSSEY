"""Shot positions are in the original physical frame. Only the display parent changes between cuts."""
from pathlib import Path
from math import sin,cos,tan,atan,degrees,radians
import json
BASE=Path(__file__).resolve().parents[1]
def local(f):
    def framed(name,pos,yaw,camera,target,lens):
        z=radians(yaw);a,b=cos(z),sin(z)
        def unplace(x):
            u,v=x[0]-pos[0],x[1]-pos[1]
            return [a*u+b*v,a*v-b*u,x[2]-pos[2]]
        placement=((-68.518,4.624,0) if 175<=f<275 else (-4.005,8.791,.0012) if 475<=f<650 else pos)
        return dict(f=f,scene=name,eye=unplace(camera),look=unplace(target),up=[0,0,1],vfov=degrees(2*atan((36.*804./1920.)/(2*lens))),origin=placement,yaw=z)
    if f<75 or f>=650:return dict(f=f,scene='Station' if f<75 else 'Titles')
    if f<175:
        u=(f-75)/99.;t=u*u*(3.-2.*u)
        p=(-64.,1.23,.0)
        eye=(-62.08+.33*u,-.66-.92*u,.178+.52*t)
        look=(-64.20+1.19*u,1.24,.316+.339*t)
        return framed('Receiver',p,0,eye,look,37.-6.*t)
    if f<275:
        u=(f-175)/99.;t=u*u*(3.-2.*u)
        p=(-68.39,5.04,.0)
        eye=(-66.38+.36*u,4.09-.78*u,.884+.355*u)
        look=(-68.23+.89*u,4.97-.11*t,.992+.008*t)
        return framed('Receiver',p,0.,eye,look,44.-7.*u)
    if f<475:
        u=(f-275)/199.
        p=(-60.68,0.,.032)
        eye=(-59.21+.28*u,-2.665-.685*u,.612+.524*u)
        look=(-60.57+1.365*u,.053-.105*u,.652+.024*u)
        return framed('Receiver',p,0.,eye,look,26.55-.45*u)
    u=min(1.,(f-475)/145.)
    t=u*u*(3.-2.*u)
    p=(-4.213,8.855,.0012)
    eye=(3.846-3.676*t,2.445-2.746*t,.791+.602*t)
    look=(.686-.84*t,8.079+2.15*t,.62+1.804*t)
    return framed('Solitude',p,80.,eye,look,32.55-10.45*t)
if __name__=='__main__':
    d=dict(fps=25,width=1920,height=804,frames=[local(f) for f in range(700)])
    (BASE/'shot/camera.json').write_text(json.dumps(d,indent=1),encoding='utf8')
