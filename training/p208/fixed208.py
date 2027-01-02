"""Measure terminal COM excursion anchored to an external 20 cm distance, not to planner time."""
from eval208 import *
def measure(p):
    with np.load(p) as a:
        c=json.loads(str(a['scenario']));q=a['qpos'];com=a['com']
        r=json.loads(str(a['result']));idx=np.where(c['dist']-q[:,0]<=.20)[0]
        if r['fall'] or not len(idx) or r['approach_done'] is None:return None
        seg=com[idx[0]:]
        return [np.ptp(seg[:,1])*100.,np.max(np.maximum.accumulate(seg[:,0])-seg[:,0])*1000.,r['position_error']*100.,r['duration']]
def main():
    rows=[]
    for c in testset('short')+testset('stop'):
        a,b=[measure(D8/'traces'/f"{c['seed']}_{tag}.npz") for tag in ('NoBrake','New')]
        if a and b:rows.append([c['seed'],*a,*b])
    table=np.array(rows);out={}
    for j,col in enumerate(['sway_cm','back_mm','final_cm','seconds']):
        a,b=table[:,1+j],table[:,5+j];dif=b-a
        out[col]=dict(before=np.median(a),after=np.median(b),delta=np.median(dif),ci95=np.percentile(np.median(np.random.default_rng(208).choice(dif,(10000,len(a))),axis=1),[2.5,97.5]))
    put(O/'fixed.json',dict(n=len(rows),measure=out,rows=rows));print(len(rows),out)
if __name__=='__main__':main()
