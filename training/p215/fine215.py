from release215 import *
if __name__=='__main__':
    prev=json.loads((RUN/'release.json').read_text());prev.sort(key=lambda x:-x['score'])
    rng=np.random.default_rng(21589);s=np.array([.0014,.0014,.012,.007,2,4,.015])
    st=np.array([r['v'] for r in prev[:6]]);out=[]
    with ProcessPoolExecutor(6) as pool:
        for i in range(6):
            vs=st[rng.integers(0,6,size=36)]+rng.normal(size=(36,7))*s
            vs[:,4]=np.clip(vs[:,4],1105,1119);vs[:,5]=np.clip(vs[:,5],1136,1160)
            out+=list(pool.map(sim,vs))
            win=sorted(out,key=lambda x:-x['score'])[:6]
            st=np.array([r['v'] for r in win]);s*=.75
            (RUN/'fine.json').write_text(json.dumps(out))
            print(i,win[0],flush=True)
            if win[0]['r']==0 and win[0]['vel']<=.50 and win[0]['imp']<2.5 and win[0]['pwr']:break
    row=win[0];v=np.array(row['v']);a=Record(export=True).walk().play(soften(v));a.store(RUN/'final.npz')
    print(summary(a));(RUN/'final.json').write_text(json.dumps(dict(v=row,grasp=p.tolist(),report=summary(a)),indent=1))
    b=dict(np.load(RUN/'take.npz'));c=dict(np.load(RUN/'final.npz'))
    for key in ['ctrl2','qpos','qvel','device2','grip2']:
        assert np.array_equal(b[key][:1102 if key in ['qpos','qvel'] else 11011],c[key][:1102 if key in ['qpos','qvel'] else 11011])
    print('same through 22.02')
