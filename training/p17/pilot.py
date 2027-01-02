"""Development splits only. Each string shows success, incomplete, collision, or fall."""
from scores import *
from field import course
import argparse
def run_one(job):
    key,s,policies=job;out=[]
    for name in policies:
        m,_,w=name.partition(':')
        r=stats(rollout(s,m,params(w or None)),s)
        out.append(('Y' if r['success'] else 'F' if not r['survival'] else 'C' if r['unsafe_contact'] else 's' if not r['stop'] else 'x')+str(round(100*r['x'])))
    return key,out
def main():
    choice=sys.argv[1]
    jobs=[];pol=sys.argv[2:]
    for j in range(4):
        seed=473000+j
        if choice=='field':
            for kind in ['sill','shards','gap','riser','lane','high','route']:
                s=course(seed,kind,.46+.08*j,.19+.006*j)
                jobs.append((kind,s,pol))
        else:
            for tag,w,ang,mag in [('arc',.26,0,0.),('right',-.26,0,0.),('rear',0.,180,9.),('side',.22,90,8.),('fore',0.,0,8.),('2hits',-.23,140,7.5)]:
                low=choice=='low'
                hits=[[54+j*10,mag*(.67 if low else 1),ang]] if mag else []
                if tag=='2hits':hits.append([146,5.,-60.])
                jobs.append((tag,case(seed,.188,w,hits,311,25,61,g=4. if low else 9.81,mu=.6 if low else .47+.08*j),pol))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(run_one,jobs))
    print('x endpoints in cm',pol)
    for key in dict.fromkeys(x[0] for x in jobs):
        print(key,*[' '.join(r[j] for k,r in rows if k==key) for j in range(len(pol))],sep=' | ')
if __name__=='__main__':main()
