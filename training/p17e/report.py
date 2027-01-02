"""Counts, conditional medians, matched differences and checks for P1.7E."""
from local import *
from collections import Counter
def summary():
    rows=load(EVAL/'episodes.json')
    groups=list(dict.fromkeys(r['group'] for r in rows))
    models=list(dict.fromkeys(r['model'] for r in rows))
    table={};differences=[]
    rng=np.random.default_rng(178505)
    metric_keys=['error_cm','foot_centre_error_cm','yaw_deg','cadence','leg_accel_rms','joint_accel_rms',
         'target_rate_rms','peak_deg','support_knee_deg','slip_mm','elbow_span_deg','arm_span_deg',
         'pelvis_range_cm','mean_forward_mps','step_cm','rotation_rms','path_mean_cm','settle_s','gate_fraction','gate_peak','pause_error_cm']
    blocks={**{k:[k] for k in groups},'flat':groups[:6],'normal':groups[:4],'disturbed':groups[4:6],'field':groups[6:]}
    for g,seq in blocks.items():
        table[g]={}
        v={k:[r for r in rows if r['model']==k and r['group'] in seq] for k in models}
        for k,x in v.items():
            assert [r['seed'] for r in x]==[r['seed'] for r in v['old']]
            counts={key:sum(r[key] for r in x) for key in ['alive','stopped','done','precise','fine','pause_ok','unsafe','crossed']}
            valid=[r for r in x if r['stopped']]
            def med(key,subset):
                vals=[r[key] for r in subset if r[key] is not None]
                return float(np.median(vals)) if vals else None
            a=table[g][k]=dict(n=len(x),**counts,reasons=Counter(r['reason'] for r in x),
                   median_stopped={key:med(key,valid) for key in metric_keys},
                   all_error_cm=med('error_cm',x),all_foot_error_cm=med('foot_centre_error_cm',x),
                   dual5=sum(bool(r['precise'] and r['foot_centre_error_cm']<=5) for r in x))
        for k in models:
            if k=='selected':continue
            pairs=list(zip(v[k],v['selected']))
            diff=np.array([y['precise']-x['precise'] for x,y in pairs])
            values=rng.choice(diff,size=(20000,len(diff))).mean(axis=1)*100
            paired=[(x,y) for x,y in pairs if x['stopped'] and y['stopped']]
            differences.append(dict(group=g,base=k,n=len(diff),wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                gain_pp=100.*float(diff.mean()),ci95_pp=np.percentile(values,[2.5,97.5]).tolist(),both_stopped=len(paired),
                paired_median_error_delta_cm=float(np.median([y['error_cm']-x['error_cm'] for x,y in paired])) if paired else None))
    train={}
    for key,path in [('flow',RUN/'flow'),('combo',RUN/'combo'),('guard',RUN/'guard'),
                    ('rhythm_1',HERE/'work_rhythm/v1'),('rhythm_2',HERE/'work_rhythm/v2'),('brake',HERE/'work_stop/stage1')]:
        records=[json.loads(ln) for ln in (path/'progress.jsonl').read_text().splitlines()]
        last=records[-1]
        assert last.get('iteration',last.get('generation'))==len(records)
        train[key]=dict(generations=len(records),steps=last['steps'],dev_steps=last.get('valid_steps',last.get('valid')))
    total={k:sum(v[k] for v in train.values()) for k in ['generations','steps','dev_steps']}
    out=dict(labels=models,groups=groups,results=table,differences=differences,bootstrap_reps=20000,
             bootstrap_seed=178505,training=train,training_total=total,observer=load(RUN/'observer/fit.json'))
    (EVAL/'report.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(total);print('group',' '.join(models),'old/new medians among stops [cm]')
    for g,sub in table.items():
        print(g,sub['old']['n'],[sub[k]['precise'] for k in models],
          [round(sub[k]['median_stopped']['error_cm'] or 0,2) for k in ('old','selected')])
    for g in ['straight','normal','flat','brake','push']:
        print(g,' ',next(d for d in differences if d['group']==g and d['base']=='old'))
    for k in ('old','selected'):
        print(k,'straight', {a:round(b,3) for a,b in table['straight'][k]['median_stopped'].items() if b is not None})
if __name__=='__main__':summary()
