"""Re-run every exported policy on the recorded seeds. Cross-check raw episode states."""
from pathlib import Path
import argparse, csv, json, math
import numpy as np
from g1_env import G1Env
from ppo import load_policy,provenance
def main(path):
    path=Path(path);out=path/'eval'
    assert json.loads((path/'config.json').read_text(encoding='utf8'))['code']==provenance()
    models={'trained':load_policy(path/'latest.pt'),'initial':load_policy(path/'initial.pt'),'fixed':lambda x: np.zeros(29)}
    rows=list(csv.DictReader((out/'episodes.csv').open(encoding='utf-8-sig')))
    summary=json.loads((out/'summary.json').read_text(encoding='utf8'))
    assert len(rows)==summary['episodes']
    envs={g:G1Env(gravity=g) for g in (4.,9.81)}
    counts=0;directions={};byid={}
    errors={key:0. for key in ('qpos','qvel','ctrl','action')}
    for r in rows:
        g=float(r['gravity']);seed=int(r['seed']);policy=r['policy'];pushed=r['push']=='True'
        env=envs[g]
        act=models[policy];obs=env.reset(seed,push=pushed)
        with np.load(out/r['trace'],allow_pickle=False) as npz:
            records={key:npz[key] for key in npz.files}
        assert env.scenario==json.loads(str(records['scenario']))
        assert np.array_equal(env.data.qpos,records['qpos'][0])
        for j in range(1,len(records['time'])):
            a=act(obs);obs,_,term,trunc,info=env.step(a)
            for key,v in [('qpos',env.data.qpos),('qvel',env.data.qvel),('ctrl',env.data.ctrl),('action',a)]:
                errors[key]=max(errors[key],float(np.max(np.abs(v-records[key][j]))))
            u,v=records['contact_offsets'][j:j+2]
            assert env.data.ncon==v-u
            assert np.array_equal(env.data.contact.geom,records['contact_geom'][u:v])
            assert info['pushed']==records['pushed'][j]
            assert abs(env.data.time-records['time'][j])<1.e-8
            counts+=1
        assert term==bool(records['terminated']) and trunc==bool(records['truncated'])
        assert info['reason']==r['reason'] and (term!=trunc)
        if pushed:
            dx=math.cos(float(r['angle_rad']));dy=math.sin(float(r['angle_rad']))
            direction=('+X' if dx>0 else '-X') if abs(dx)>=abs(dy) else ('+Y' if dy>0 else '-Y')
            k=str(g)+'/'+policy+'/'+direction
            a=directions.setdefault(k,[0,0]);a[0]+=int(r['survived']);a[1]+=1
            byid.setdefault((g,seed),{})[policy]=[int(r['survived']),r['recovery_status'],r['recovery_s']]
    assert max(errors.values())<1.e-8
    changes=[{'gravity':g,'seed':seed,**p} for (g,seed),p in byid.items() if len({(a[0],a[1]) for a in p.values()})>1]
    res={'episodes':len(rows),'steps':counts,'max_absolute_error':errors,'status_changes':changes,
        'directional_survival_n_over_total':directions}
    print(json.dumps(res,indent=1))
    (out/'validation.json').write_text(json.dumps(res,indent=2),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',default='runs/trial');main(ap.parse_args().run)
