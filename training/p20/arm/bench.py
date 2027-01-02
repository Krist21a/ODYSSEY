"""Separate fixture-only benchmark. No parameters are fitted on these 24 cases."""
from test_stand import *
def suite():
    yield dict(seed=2015010,capture=True)
    for i,res in enumerate((.7,1.3,2.,3.5,4.2)):
        yield dict(seed=2015010,resistance=res)
    # Nine-centimetre lateral spread and 5 cm fore-aft among 12 deterministic stops.
    for i,(dx,dy) in enumerate(((-.025,-.045),(-.025,0.),(-.025,.045),(-.008,-.045),(-.008,0.),(-.008,.045),(.008,-.045),(.008,0.),(.008,.045),(.025,-.045),(.025,0.),(.025,.045))):
        yield dict(seed=2160000+i,dx=dx,dy=dy,angle=(-1.)**i*.069,resistance=(1.,1.5,2.25,3.15)[i%4],mu=(.47,.61,.745)[i//4])
    for i,tag in enumerate(['idle','abort','near','locked']):
        yield dict(seed=2160050+i,mode=tag,locked=tag=='locked',capture=tag=='locked',outname=tag)
    for i in range(2):
        yield dict(seed=2160060+i,gravity=4.,resistance=1.+i)
def freeze():
    fs=[D/'servo.py',D/'kinematic.py',D/'test_stand.py',D/'bench.py',T/'p116'/'cabinet.py',T/'p113'/'run'/'frozen.npz',D.parent/'walk20.py']
    return {p.relative_to(T).as_posix():sha(p) for p in fs}
def main():
    base.verify()
    tests=list(suite());assert len(tests)==24
    config=freeze()
    results=[]
    for i,t in enumerate(tests):
        o=run(**t,verbose=False)
        o['stand_success']=bool(o['light'] and o['open'] and o['phases'].get('done',0.) and not o['fall'] and o['dual_contact_final']>=.95 and o['final_velocity']<.08 and o['final_tilt']<.15)
        print(i,o['mode'],round(o['peak'],2),round(o['peak_tilt'],3),round(o['door'],2),round(o['lever'],2),o['light'],o['stand_success'],o['other_contacts'],flush=True)
        results.append(o)
        put(D/'bench.json',dict(config=config,results=results))
    put(D/'stand.json',results[0])
    assert freeze()==config
if __name__=='__main__':main()
