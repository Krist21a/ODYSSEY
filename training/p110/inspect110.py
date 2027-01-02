from common110 import *
class Watch(protect19.Controller):
    def __init__(self,p=None):
        super().__init__(release19.weights()[1]);self.i=0
        global watch
        watch=self;self.logs=[]
    def act(self,e,v,w,cue):
        q=e.data.qpos;u=e.data.qvel
        x,y,wx,wy=self.guard.estimate or (0,0,0,0)
        vx,vy=u[0]-x,u[1]-y
        rx,ry=u[3]-wx,u[4]-wy
        y0=math.atan2(2*(q[3]*q[6]+q[4]*q[5]),1-2*(q[5]**2+q[6]**2))
        c=math.cos(y0);s=math.sin(y0)
        vals=[self.i,math.cos(self.phase),u[0]*c+s*u[1],u[1]*c-u[0]*s,vx*c+vy*s,vy*c-vx*s,ry,-rx,self.guard.gate,self.risk,self.pace.px,self.pace.py]
        self.i+=1;self.logs.append(vals)
        return super().act(e,v,w,cue)
if __name__=='__main__':
    w=Watch();print('z',w.z,'pace',w.pace.p,'guard',w.guard.cfg,'stride',w.p)
    for seed in map(int,sys.argv[1:] or [2884501]):
        s=old(seed);print(s)
        for spec in (s,{**s,'pulses':[]}):
            r=rollout(spec,Watch);print('fell',r.fall,r.n,'matched',fingerprint(r)==fingerprint(run('p19',spec)))
            j=s['pulses'][0][0]
            print(' tick cosPhase    vx    vy   Δvx    Δvy   Δwy   -Δwx   gate  risk   px   py   tilt    CT      footXY')
            for i in range(j-6,min(r.n,j+51)):
                if i>j+7 and (i-j)%4:continue
                print(''.join('%6.2f'%a for a in watch.logs[i]),'%5.1f'%math.degrees(r.t[i,4]),r.ct[i].astype(int),np.round(r.ft[i,:,:2]-r.t[i,:2],2).flatten())
            a=np.array(watch.logs)[30:];print('max',abs(a).max(0))
