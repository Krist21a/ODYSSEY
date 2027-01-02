from select208 import *
def tune():
    # A conservative tube near stable modes. Keep the base and command fixed.
    rng=np.random.default_rng(208761)
    specs={};batch=[]
    for j in range(11):
        z=np.zeros(14);z[[0,1,2,3,4,7,9,10,11,12,13]]=rng.uniform([-.2,-.55,-.06,-.065,-.07,-.13,-.06,-.8,-.4,-.6,-.3],[.3,.03,.06,.08,.07,.06,.06,.15,.4,.2,.35])
        for i in range(5):
            d=z*(i+1)*.185
            specs[f't{j}_{i}']=dict(epoch=[36,16,4][j%3],gain=[.60,.72,.82][j%3],arm=.025*(i+1),delta=d.tolist())
    with ProcessPoolExecutor(12) as pool:
        for name,count,ds in [('tube',4,[5.]),('checktube',12,[8.,12.])]:
            for tag,spec in specs.items():publish(tag,**spec)
            cs=[case(2182680+j+count*2,.405,ds[j%len(ds)]) for j in range(count)]
            jobs=[(tag,c,False) for tag in specs for c in cs]
            results=list(pool.map(task,jobs));out=[]
            for i,(tag,spec) in enumerate(specs.items()):
                a=results[i*count:(i+1)*count];m=summary(a)
                g=grade(m)+17*min(m['gap'],.23)-15*abs(m['cruise']-.414)-.008*abs(m['spm']-110)+1.4*m['score_style']
                out.append(dict(tag=tag,spec=spec,grade=g,**m,records=a))
            out.sort(key=lambda row:-row['grade']);put(O/(name+'.json'),out)
            for row in out[:8]:print(name,row['tag'],*[round(float(row[k]),4) for k in ['success','strict','fall','gap','spm','cruise','score_style','terminal_sway','grade']],flush=True)
            specs={r['tag']:r['spec'] for r in out[:8]}
if __name__=='__main__':tune()
