from init213 import *
def audit13(p):
    with np.load(p) as z:
        c=json.loads(str(z['scenario']));u=z['ctrl2'];q=z['qpos'];v=z['qvel']
        m,d,mon,*_=config(c)
        max_q=max_v=0.
        for i,t in enumerate(u[1:],1):
            d.ctrl[:]=t
            mj.mj_step(m,d);mon.step(d)
            if i%10==0:
                max_q=max(max_q,np.abs(q[i//10]-d.qpos).max())
                max_v=max(max_v,np.abs(v[i//10]-d.qvel).max())
        out=dict(file=p.name,max_q=max_q,max_v=max_v,peak_diff=abs(mon.peak_l-float(json.loads(str(z['result']))['peak'])))
        print(out,flush=True)
        return out
if __name__=='__main__':
    rows=[audit13(p) for p in sorted((W13/'film').glob('2533100_P205_normal_P21?.npz'))]
    put(W13/'replay.json',rows)
