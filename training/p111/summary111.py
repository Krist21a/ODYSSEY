"""Post-freeze comparisons. Count failures and retain paired denominators."""
from core111 import *
from eval111 import seal
from collections import Counter

def comparison(a,b,rng):
    d=np.array(b)-np.array(a)
    plus=int((d>0).sum());minus=int((d<0).sum());n=plus+minus
    ci=np.percentile(rng.choice(d,(5000,len(d))).mean(1),[2.5,97.5])
    exact=min(1.,sum(math.comb(n,i) for i in range(min(plus,minus)+1))*2./2**n)
    return dict(pairs=len(d),diff=d.mean(),ci95=ci,gains=plus,losses=minus,unadjusted_p=exact)
def detail(group,names,rng):
    assert all([r['family'] for r in g]==list(names) for g in group)
    counts={};paired={};change={}
    for k in ('alive','recovered','precise','done','step_adjusted','step_recovered','resumed','same_cue_resumed','step_resumed','post_cue_pass'):
        v=[ [r[k] for r in g] for g in group if all(r.get(k)!=None for r in g)]
        if not v:continue
        vals=np.array(v,dtype=int)
        counts[k]=[len(v)]+vals.sum(0).tolist()
        change[k]={names[j]:comparison(vals[:,j],vals[:,-1],rng) for j in range(len(names)-1)}
    for k in ('roll_open_deg','early_arm_deg','shoulder_peak_deg','late_arm_deg','arm_speed','early_peak_deg','late_cadence',
              'post_pose_deg','post_com_error_mps','peak_deg','slip_mm','mean_forward_mps','cadence','advance_cm',
              'com_transfer_cm','correct_side','short_fraction','switch_jerk','error_cm'):
        v=np.asarray([[r[k] for r in g] for g in group if all(r['alive'] and r.get(k)!=None for r in g)])
        if len(v):paired[k]=[len(v)]+np.median(v,axis=0).tolist()
    return dict(names=names,n=len(group),counts=counts,paired=paired,delta=change)
def summary():
    seal()
    rows=load(DEST/'episodes.json')
    v=load(DEST/'variants.json')
    assert len(rows)==771 and len(v)==224
    allrows={(r['seed'],r['family']):r for r in rows+v}
    rng=np.random.default_rng(660411)
    out={}
    plans=load(DEST/'specs.json')
    for label,names,criterion in [
        ('new',NAMES,lambda g,c:g in ('push','brake')),
        ('moving',NAMES,lambda g,c:g=='push' and c!='brake'),
        ('same',NAMES,lambda g,c:g=='push' and c=='continue'),
        ('braking',NAMES,lambda g,c:g=='brake' or g=='push' and c=='brake'),
        ('straight',NAMES,lambda g,c:g=='street'),
        ('continuous',NAMES,lambda g,c:g=='chain'),
        ('regression',NAMES,lambda g,c:g=='history' and c!='P19'),
        ('ablation',('student','no_arms','p111'),lambda g,c:g in ('push','brake')),
        ('arm_pair',('no_arms','p111'),lambda g,c:g in ('push','brake'))]:
        group=[[allrows[s['seed'],n] for n in names] for g,c,s in plans if criterion(g,c)]
        data=out[label]=detail(group,names,rng)
        print(label,[data['counts'].get(k) for k in ('alive','precise','resumed','step_resumed','same_cue_resumed')])
    unforced=0;calls=0
    for g,c,s in plans:
        seed=s['seed']
        field='twin_hash' if s['pulses'] else 'hash'
        unforced+=int(len({allrows[seed,n][field] for n in NAMES})==1)
        r=allrows[seed,'p111'];calls+=r['twin_plans'] if s['pulses'] else r['plans']
    old=load(TEST/'episodes.json')
    original={(x['seed'],x['family']):x for x in old}
    keep=[x for x in rows if x['suite']=='history' and x['family']!='p111']
    assert len(keep)==242 and all(x['hash']==original[x['seed'],x['family']]['hash'] for x in keep)
    out['checks']=dict(unchanged_no_push=unforced,total=len(plans),unforced_calls=calls,reused=len(keep),
        triggers=Counter(a for x in rows if x['family']=='p111' and x['suite'] in ('push','brake') for a in x['skills']))
    print(out['checks'])
    if (DEST/'stress.json').exists():
        stress=load(DEST/'stress.json');info={}
        for tag in dict.fromkeys(r['suite'] for r in stress):
            info[tag]={}
            for name in ('p19','p111','predict'):
                sel=[r for r in stress if r['suite']==tag and r['family']==name]
                if sel:info[tag][name]=[len(sel)]+[sum(r[k] for r in sel) for k in ('alive','precise','done','triggers')]
        out['stress']=info
    save(DEST/'summary.json',out)
    return out
if __name__=='__main__':summary()
