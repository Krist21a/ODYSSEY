import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from trial import *
opts=[dict(lead=l,ramp=r,knee=k,roll=o,hip=h,damping=d,center=c) for l,r,k,o,h,d,c in [
(-.17,.2,.8,.4,.15,.1,.1),(-.19,.18,.6,.5,.0,.0,.0),(-.2,.15,.8,.7,.2,0.,0.),(-.21,.14,.8,0.,0.,0.,0.),
(-.23,.15,.85,.45,0.,.3,.1),(-.12,.22,.45,.25,.12,-.35,-.1)]]
if __name__=='__main__':run('second',opts,[1,0,2])

