"""Recheck the reference controller, prefix causality, tempo response and checkpoint loading."""
from sim17e import *
from test17e import check_freeze
from measures import landing_events
import tempfile,subprocess,shutil
def validate():
    selected=check_freeze()
    a=case(1774040,.217,.221,[],270,25,82)
    ref=lab.rollout(a,'mixed',params('mixed'))
    old=rollout(a,'policy17e','old')
    for m,n in zip(ref[:4],(old.t,old.ct,old.ft,old.low)):assert np.array_equal(m,n)
    s=motion(1774108,[(102,.213,0.),(128,.186,.27)],(),.59)
    other=motion(1774108,[(102,.213,0.),(128,.285,-.18)],(),.59)
    r=rollout(s,'policy17e','selected')
    for spec,end in [(other,127),(dict(s,pulses=[[103,6.74,166.]]),103)]:
        b=rollout(spec,'policy17e','selected')
        assert np.array_equal(r.q[:end+1],b.q[:end+1]) and np.array_equal(r.ctrl[:end+1],b.ctrl[:end+1])
        assert not np.array_equal(r.ctrl[:end+19],b.ctrl[:end+19])
    report=dict(selected=selected,same_baseline=True,unseen_future_command=True,unseen_future_push=True)
    rows=load(EVAL/'episodes.json');specs={v['seed']:v for g,v in load(EVAL/'cases.json')}
    speed={}
    for label in ('old','selected'):
        med=[]
        for row in rows:
            if row['group']!='tempo' or row['model']!=label:continue
            with np.load(EVAL/row['path']) as z:
                ev=landing_events(SimpleNamespace(ct=z['contact']))[:,0]
                seg=specs[row['seed']]['segments']
                med.append([[v,float(np.linalg.norm(z['track'][b,:2]-z['track'][a,:2])/((b-a)*DT)),
                             float(((ev>=a)&(ev<b)).sum()*60/(DT*(b-a)))] for a,b,v,w in seg])
        speed[label]=dict(n=len(med),median_cmd_speed_cadence=np.median(med,axis=0))
    report['tempo']=speed
    report['above_half']={g:sum(r['gate_peak']>.5 for r in rows if r['group']==g and r['model']=='selected')
                          for g in ['straight','curve','push','brake']}
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='qa_resume_e_') as d:
        # Place the immutable model and source in a scratch tree. No test data are copied.
        root=Path(d)
        files=load(RUN/'policies/frozen.json')['hashes']
        for f in files:
            if f.startswith('training/p17e/run/policies/'):continue
            (root/f).parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(ROOT/f,root/f)
        for f in [*HERE.glob('*.py'),TRAIN/'p17/scores.py',TRAIN/'p17/mixed.py',TRAIN/'p17/run/joint/best.npy']:
            (root/f.relative_to(ROOT)).parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(f,root/f.relative_to(ROOT))
        shutil.copytree(ROOT/'ASTERIA/assets/unitree_g1',root/'ASTERIA/assets/unitree_g1',dirs_exist_ok=True)
        target=root/'training/p17e/run/guard'
        outputs=[]
        for j in range(2):
            shutil.copytree(RUN/'guard',target,dirs_exist_ok=True)
            subprocess.run([sys.executable,'-B','p17e/tune.py','--stage','guard','--resume','--generations','1',
                '--pop','12','--batch','4','--valid','15','--interval','5','--sigma','.77','--seed','178461',
                '--workers','8'],cwd=root/'training',check=True,stdout=subprocess.DEVNULL)
            with np.load(target/'state.npz') as z:outputs.append(dict(z))
        x,y=outputs
        with np.load(RUN/'guard/state.npz') as orig:
            assert all(np.array_equal(x[k],y[k]) for k in x)
            assert int(x['iteration'])==int(orig['iteration'])+1
            assert np.linalg.norm(orig['mean']-x['mean'])>0.
            report['resume']=dict(original=int(orig['iteration']),scratch=int(x['iteration']),
                train_steps_each=int(x['steps']-orig['steps']),same_optimizer=True,changed_mean=True)
    check_freeze()
    save(EVAL/'checks.json',report);print(encode(report))
if __name__=='__main__':validate()
