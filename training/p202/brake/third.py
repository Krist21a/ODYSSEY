import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from trial import *
opts=[dict(lead=l,ramp=r,knee=0.,roll=0.,hipv=h,damping=d,center=0.,halt=a) for l,r,h,d,a in [
(-.19,.18,0.,0.,.75),(-.16,.21,0.,0.,.95),(-.18,.2,0.,0.,.45),(-.1,.26,.2,0.,0.),(-.1,.26,-.2,0.,0.),(-.2,.18,0.,.18,.7)]]
if __name__=='__main__':run('third',opts,[1,0,2])
