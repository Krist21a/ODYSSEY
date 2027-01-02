from control206 import *
def verify(path):
    with np.load(path) as a:
        c=json.loads(str(a['scenario']));r=json.loads(str(a['result']))
        m,d,mon,feet,x,y=load_world(dict(c,dist=500.) if r['flat'] else c)
        if r['flat']:
            for idx in range(m.ngeom):
                if m.geom(idx).name.startswith('cab_'):
                    m.geom_contype[idx]=m.geom_conaffinity[idx]=0;m.geom_rgba[idx,3]=0
        meter=FootMeter(m,feet)
        q=a['qpos'];v=a['qvel'];u=a['ctrl']
        assert len(q)==len(v)==len(u)==r['steps']+1 and np.array_equal(q[0],d.qpos)
        for i,act in enumerate(u[1:],1):
            d.ctrl[:]=act
            for _ in range(10):
                mj.mj_step(m,d);meter.step(d)
            assert np.array_equal(q[i],d.qpos) and np.array_equal(v[i],d.qvel)
        return dict(file=path.name,sha=sha(path),seed=c['seed'],steps=r['steps']*10,max_x=q[:,0].max()-q[0,0],terminal_x=q[-1,0],error=r['position_error'],success=r['success'],fall=r['fall'],**meter.summary(q[-1,0]-q[0,0]))
if __name__=='__main__':
    for name in sys.argv[1:]:
        items=list(sorted((R6/name).glob('*.npz')))
        with ProcessPoolExecutor(4) as ex:rows=list(ex.map(verify,items))
        put(R6/(name+'_verify.json'),rows)
        print(name,len(rows),sum(r['steps'] for r in rows),sum(r['max_x']>=19.95 for r in rows),np.median([r['slip_mm_m'] for r in rows]),flush=True)
