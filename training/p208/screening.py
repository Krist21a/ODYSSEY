from search208 import *
def checkpool(pool,weights,cases,save,base='match0'):
    rows=[]
    for i,z in enumerate(weights):
        a=list(pool.map(sim,[(c,z,base,True) for c in cases]))
        info=dict(idx=i,z=z,score=np.mean([quality(r,.415,1)+r['ok'] for r in a]),passed=sum(r['ok'] for r in a),fall=sum(r['fall'] for r in a),**{k:np.median([r[k] for r in a]) for k in ['gap','v','spm','style','slip','sway']},episodes=a)
        rows.append(info);put(O/(save+'.json'),rows)
        print(i,info['passed'],info['fall'],*[round(info[k],4) for k in ['score','gap','v','spm','style','slip']],flush=True)
    return rows
if __name__=='__main__':
    a=data(O/'stride.json')
    zs=[a[i][k] for i in [6,8,9,10,11,13,15,18,21,23] if i<len(a) for k in ['new','best']]
    with ProcessPoolExecutor(10) as pool:
        rows=checkpool(pool,zs,[case(i,.405,4. if i%4<2 else 7.) for i in range(2182110,2182120)],'screened')
        win=max(rows,key=lambda r:r['score']-r['fall']*.3)
        put(O/'init.json',win)
