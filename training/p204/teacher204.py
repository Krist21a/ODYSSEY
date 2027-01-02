"""Full-batch Adam on rescaled, phase aligned CMU G1 joint and contact reference."""
from base204 import *
def dataset():
    with np.load(T/'p115/run/teacher.npz') as a:
        y=np.c_[a['wave'],a['L_contact'],a['R_contact']]
    phase=np.arange(len(y))*2*np.pi/len(y)
    x=np.column_stack([f(phase*k) for k in range(1,5) for f in (np.sin,np.cos)])
    with np.load(T/'p18/rawhuman/16_33.npz') as a:
        pos=a['root'][:,0];t=a['time'];v=np.gradient(pos,t)
        v=np.convolve(np.pad(v,12,mode='edge'),np.ones(25)/25,mode='valid')
        stop=np.clip(np.interp(np.linspace(t[-1]-1.32,t[-1],128),t,v)/v[:80].mean(),0,1)
    return x,y,stop
def fit(seed,n,path,resume=True):
    x,y,stop=dataset();use=(np.arange(len(y))%5!=0)
    center=y[use].mean(0);scale=y[use].std(0).clip(.02)
    target=(y-center)/scale;rng=np.random.default_rng(seed)
    params=[rng.normal(size=(8,32))*.31,np.zeros(32),rng.normal(size=(32,15))*.22,np.zeros(15)]
    m=[p*0 for p in params];v=[p*0 for p in params];step=0;history=[]
    if resume and path.is_file():
        with np.load(path) as a:
            step=int(a['step']);history=a['history'].tolist()
            assert seed==int(a['seed'])
            for tag,arr in zip('pmv',[params,m,v]):
                for j in range(4):arr[j]=a[tag+str(j)]
    def forward():
        h=np.tanh(x@params[0]+params[1]);return h,h@params[2]+params[3]
    for i in range(step+1,n+1):
        h,p=forward();err=p-target
        g=err*use[:,None]/use.sum()
        b=(g@params[2].T)*(1.-h*h)
        for j,grad in enumerate([x.T@b,b.sum(0),h.T@g,g.sum(0)]):
            m[j]=.9*m[j]+.1*grad;v[j]=.999*v[j]+.001*grad**2
            params[j]-=.018*m[j]/(1-.9**i)/(np.sqrt(v[j]/(1-.999**i))+1e-8)
        if i%20==0 or i==1:history.append([i,float(np.mean(err[use]**2)),float(np.mean(err[~use]**2))])
    wave=forward()[1]*scale+center
    values={tag+str(j):val for tag,arr in zip('pmv',[params,m,v]) for j,val in enumerate(arr)}
    if path:np.savez(path,**values,wave=wave,stop=stop,step=n,seed=seed,history=history,scale=scale,center=center)
    return wave,history
if __name__=='__main__':
    for seed in read(R4/'protocol.json')['seed']:
        path=R4/f'net{seed}.npz'
        if not path.exists():fit(seed,80,path)
        w,h=fit(seed,400,path);np.testing.assert_array_equal(w,fit(seed,400,None,False)[0])
        print(seed,h[0],h[-1],'resume exact')
    put(R4/'reference.json',dict(sources={str(k):sha(T/k) for k in ['p115/run/teacher.npz','p18/rawhuman/16_33.npz']},train=['07_04','07_05'],stop='16_33',reserved='08_04',validation='interleaved phase bins, not subjects'))
