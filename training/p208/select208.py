"""Dev population selection. Input labels reflect the exact saved PPO epoch."""
from eval208 import *
def publish(tag,epoch,coeff=1.,gain=1.,mode=7,arm=0.,folder='main',delta=None):
    ref=load('match0')
    if epoch:
        p=np.load(O/folder/f'{epoch:03}.npz')
        for k in ref:ref[k]+=coeff*(p[k]-ref[k])
    z=np.array(data(O/'init.json')['z'])*gain
    if arm:z=np.r_[z,arm]
    if delta is not None:z[:14]+=np.array(delta)
    np.savez(O/(tag+'.npz'),**ref,mode=mode,synergy=z,arm=arm,coeff=coeff,epoch=epoch,gain=gain,folder=folder)
def grade(m):
    return (m['success']+.25*m['strict']-2.5*m['fall'])/m['n']+6*min(.24,m['gap'])-3.5*abs(m['cruise']-.413)+1.6*m['score_style']-2*m['terminal_sway']
def compare(specs,cs,dest,n):
    rows=[]
    for tag,spec in specs.items():publish(tag,**spec)
    with ProcessPoolExecutor(n) as ex:
        for tag,spec in specs.items():
            a=list(ex.map(task,[(tag,c,False) for c in cs]));met=summary(a)
            row=dict(tag=tag,spec=spec,grade=grade(met),**met,records=a)
            rows.append(row);put(O/(dest+'.json'),rows)
            print(tag,*(round(float(row[k]),4) for k in ['success','strict','fall','gap','spm','cruise','score_style','terminal_sway','grade']),flush=True)
    return rows
def focus():
    a=data(O/'main/history.json')
    cand=[r['epoch'] for r in sorted(a,key=lambda a:-a.get('score',-100)) if 'dev' in r][:5]
    specs={f'w{j}g{int(g*100)}':dict(epoch=j,gain=g) for j in [0]+cand for g in [1.,.72,.46]}
    return compare(specs,[case(2182400+j,.405,4. if j<5 else 8.) for j in range(10)],'focus',10)
if __name__=='__main__':
    if sys.argv[1]=='early':
        compare({f'p{j}':dict(epoch=j) for j in [0,4,8,12,16]},[case(2182320+j,.405,5.) for j in range(8)],'early',4)
    else:focus()
