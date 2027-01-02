"""Cross-check grouped reports against the frozen protocol, source files and release ledger."""
from eval204 import O,T,RUN,force,jobs,read,write
from pathlib import Path
import numpy as np
import json


def verify():
    protocol=read(RUN/'protocol.json')
    ledger={(r['seed'],r['tag']):r for r in read(RUN/'trials.json')}
    schedule={(c['seed'],tag):c for c,tag,_ in read(RUN/'evaluation.json')['jobs']}
    checked=[];substeps=0;indices=set()
    for group in ['holdout','extended','rediagnose']:
        path=O/group;rows=read(path/'trials.json')
        expected={(int(p.stem.split('_')[0]),tag) for p,tag in jobs(group)}
        assert len(rows)==len(expected) and {(r['seed'],r['tag']) for r in rows}==expected
        assert len(expected)==len(jobs(group))
        meta=read(path/'manifest.json')
        for r in rows:
            key=r['seed'],r['tag']
            if group=='rediagnose' and r['tag']=='P203':continue
            assert key not in indices
            indices.add(key)
            z=ledger[key];case=schedule[key]
            assert meta['cases'][str(r['seed'])]==case
            assert (z['hash'],z['sha'],z['success'])==(r['hash'],r['source'],r['success'])
            assert force.digest(T/r['path'])==r['source']
            assert r['verified_substeps']==z['steps']*10
            if r['approach_done'] is not None:
                assert abs(r['pre_material_mm']+r['stop_material_mm']+r.get('post_material_mm',0)-r['material_mm'])<1e-7
            substeps+=r['verified_substeps']
        checked.append(group)
    assert indices==set(ledger)==set(schedule)
    main=read(O/'holdout/trials.json')
    paired=[r for r in main if r['seed'] in {c['seed'] for c in protocol['test'][:protocol['paired']]}]
    assert len(paired)==64 and len([r for r in main if r['tag']=='P204'])==100
    assert all(len({r['initial_hash'] for r in paired if r['seed']==i})==1 for i in {r['seed'] for r in paired})
    old=[r for r in read(O/'legacy/trials.json') if r['tag']=='P203']
    for key,reference in [('cruise_speed',.42833),('cruise_cm',20.08487),('cadence_spm',128.47966),('slip_mm',98.27740),('balance_lag_s',.34),('position_cm',2.20019)]:
        assert abs(np.median([r[key] for r in old])-reference)<.00002
    html=(O/'holdout/paired.html').read_text(encoding='utf8')
    assert '/*DATA*/' not in html and '2144115' in html and '2144100' in html
    out=dict(groups=checked,episodes=len(indices),substeps=substeps,paired_seeds=protocol['paired'],legacy_regression=True,
             protocol=force.digest(RUN/'protocol.json'),ledger=force.digest(RUN/'trials.json'),
             reports={g:force.digest(O/g/'report.md') for g in checked})
    write(O/'verification.json',out);print(out)


if __name__=='__main__':verify()
