from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'p17'),str(HERE.parent/'p16'),str(HERE.parent)]
from scores import *
from rhythm import INIT,STORE
def main():
    pp=np.load(sys.argv[1]) if len(sys.argv)>1 else INIT
    options=[(.19,0),(.19,.26),(.19,-.26),(.28,0),(.28,.26),(.33,-.26),(.36,.24),(.4,0),(.43,-.3),(.0,.3)]
    for v,w in options:
        s=case(1100021,v,w,n=275,start=25,stop=65)
        r=rollout(s,'rhythm',pp)
        d=stats(r,s)
        t,c,f,l,*_=r
        print(v,w,len(t),t[-1,[0,1,3,4,10]].round(3),'miss %.3f yaw %.2f'%(d['miss_m'],d['yaw_error_deg']),'slip %.3f'%t[:,9].sum(),'lift',l[50:,0].max().round(3),'lat swing',np.std(t[50:,1]).round(3),'DS',c[50:].all(1).mean().round(3))
if __name__=='__main__':main()
