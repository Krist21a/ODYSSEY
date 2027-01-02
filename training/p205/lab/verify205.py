"""Cross-check grouped reports against the frozen protocol, source files and release ledger."""
from eval205 import O,T,RUN,force,jobs,read,write
from pathlib import Path
import numpy as np
import json


def verify():
    protocol=read(RUN/'protocol.json')
    check=read(RUN/'evaluation.json')
    assert check['frozen']==force.digest(RUN/'frozen.npz') and check['protocol']==force.digest(RUN/'protocol.json')
    with np.load(RUN/'frozen.npz') as a:
        weights=a['params'].copy()
        assert str(a['source'])==force.digest(RUN/'choice.json')
    ledger={(r['seed'],r['tag']):r for r in read(RUN/'trials.json')}
    schedule={(c['seed'],tag):c for c,tag,_ in read(RUN/'evaluation.json')['jobs']}
    checked=[];substeps=0;indices=set()
    for group in ['holdout','extended']:
        path=O/group;rows=read(path/'trials.json')
        expected={(int(p.stem.split('_')[0]),tag) for p,tag in jobs(group)}
        assert len(rows)==len(expected) and {(r['seed'],r['tag']) for r in rows}==expected
        assert len(expected)==len(jobs(group))
        meta=read(path/'manifest.json')
        for r in rows:
            key=r['seed'],r['tag']
            if r['tag']=='P205':
                with np.load(T/r['path']) as a:np.testing.assert_array_equal(a['policy205'],weights)
            assert key not in indices
            indices.add(key)
            z=ledger[key];case=schedule[key]
            assert meta['cases'][str(r['seed'])]==case
            assert (z['hash'],z['sha'],z['success'])==(r['hash'],r['source'],r['success'])
            assert force.digest(T/r['path'])==r['source']
            assert r['verified_substeps']==z['steps']*10
            if r['approach_done'] is not None:
                assert abs(r.get('pre_material_mm',0)+r.get('stop_material_mm',0)+r.get('post_material_mm',0)-r['material_mm'])<1e-7
            substeps+=r['verified_substeps']
        checked.append(group)
    assert indices==set(ledger)==set(schedule)
    main=read(O/'holdout/trials.json')
    paired=[r for r in main if r['seed'] in {c['seed'] for c in protocol['test'][:protocol['paired']]}]
    assert len(paired)==48 and len([r for r in main if r['tag']=='P205'])==100
    assert all(len({r['initial_hash'] for r in paired if r['seed']==i})==1 for i in {r['seed'] for r in paired})
    assert len(main)==132 and len(indices)==138
    assert {r['seed'] for r in paired}==set(range(2155100,2155116))
    assert all(set(r['tag'] for r in paired if r['seed']==i)=={'P203','P204','P205'} for i in range(2155100,2155116))
    html=(O/'holdout/paired.html').read_text(encoding='utf8')
    assert '/*DATA*/' not in html and '2155115' in html and '2155100' in html
    out=dict(groups=checked,episodes=len(indices),substeps=substeps,paired_seeds=protocol['paired'],fixed_policy=True,
             protocol=force.digest(RUN/'protocol.json'),ledger=force.digest(RUN/'trials.json'),
             reports={g:force.digest(O/g/'report.md') for g in checked})
    write(O/'verification.json',out);print(out)


if __name__=='__main__':verify()
