"""Independent check against the original 50 Hz simulator records, before 25 Hz decimation."""
from pathlib import Path
import json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
TRAIN=HERE.parents[1]
TAKES=[(75,175,40,9760000,'transfer'),(175,275,24,9133012,'p113'),(275,475,0,9113019,'p113'),(475,650,46,9143002,'p113')]
def source_inputs(reference=None):
    pulses=[];events=[]
    origin=np.zeros(700,int);clock=np.zeros(700,int)
    for a,b,first,seed,k in TAKES:
        table=TRAIN/'p113'/('run/eval' if k=='p113' else 'film/transfer')
        path=table/'traces'/f'{seed}_{k}.npz'
        meta=next(x for x in json.loads((table/'episodes.json').read_text('utf8')) if x['seed']==seed and x['family']==k)
        with np.load(path) as z:
            assert hashlib.sha256(b''.join(z[key].tobytes() for key in ('qpos','qvel','ctrl'))).hexdigest()==meta['hash']
            ticks=first+np.arange(b-a)*2
            if reference is not None:
                for key in ('qpos','qvel','feet','push'):
                    np.testing.assert_allclose(reference[key][a:b],z[key][ticks],atol=1.e-5,rtol=1.e-5)
            origin[a:b]=seed
            clock[a:b]=ticks
            c=z['contact'];load=z['load']
            # Respect all three pre-contact and both contact frames at their original sampling rate.
            events0=np.argwhere((~c[:-4])&(~c[1:-3])&(~c[2:-2])&c[3:-1]&c[4:])
            for i,j in events0:
                i+=3
                if first<=i<first+(b-a)*2:
                    events.append(dict(frame=a+(int(i)-first)*.5,side=int(j),load=float(load[i:i+4,j].max()),tick=int(i),seed=seed))
            force=np.linalg.norm(z['push'],axis=1)
            onset=np.flatnonzero((force>1.e-7)&np.r_[True,force[:-1]<=1.e-7])-1
            for j in onset:
                if first<=j<first+2*(b-a):
                    pulses.append((a+(int(j)-first)*.5)/25)
    return events,pulses,origin,clock
if __name__=='__main__':
    with np.load(HERE.parent/'shot/independent.npz') as z:events,hits,_,_=source_inputs(dict(z))
    print('Source footsteps',len(events),[(e['frame']/25,e['side'],int(e['load'])) for e in events])
    print('External impulse starts',hits)
