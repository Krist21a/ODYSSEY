"""Rebuild independent force histories and pair all variants including the uncorrected ablation."""
from pathlib import Path
import sys,time,json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'lab'))
from run import job,write,table,digest
import report
A=H/'stance';D=A/'holdout'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def one(j):
    c,n,g=j
    f=A/'traces'/f"{c['seed']}_{n}.npz"
    for _ in range(240):
        if f.exists() and any(x['trace']==f.name for x in read(A/'results.json')):break
        time.sleep(.8)
    else:raise TimeoutError(str(f))
    row,ev,case=job((f,n,A/'forces'))
    assert c==case
    with np.load(f) as a:
        r=json.loads(str(a['result']))
        row.update(**{k:r.get(k) for k in ('control','cycle')})
        row.update(end_width=100*np.ptp(a['feet'][-1,:,:,1].mean(1)))
        if n=='release' and c['group']=='regular':
            path=A/'traces'/f"{c['seed']}_base.npz"
            while not path.exists() or not any(x['trace']==path.name for x in read(A/'results.json')):time.sleep(.5)
            with np.load(path) as b:
                i=round((r['approach_done']+.48)*50)
                for k in ('qpos','qvel','ctrl','com','feet'):np.testing.assert_array_equal(a[k][:i],b[k][:i])
    return row,ev
def main():
    cfg=read(A/'protocol.json');jobs=cfg['jobs']
    for dest in (D,A/'challenge'):dest.mkdir(parents=True,exist_ok=True)
    data=[];events=[]
    with ProcessPoolExecutor(4) as pool:
        for r,ev in pool.map(one,jobs):
            data.append(r);events.extend(ev)
            if len(data)%12==0:print(len(data),flush=True)
    raw=read(A/'results.json')
    assert len(raw)==len(data)==74
    for r,o in zip(data,raw):
        assert r['source']==o['sha'] and r['success']==o['success']
        r.update({k:o[k] for k in ('jerk','arm_jerk','lat_acc','late','step_cm','idle','count','overlap')})
    for group,dst in [(True,D),(False,A/'challenge')]:
        a=[r for r in data if (r['group']=='regular')==group];seeds=set(r['seed'] for r in a)
        write(dst/'trials.json',a);table(dst/'trials.csv',a);table(dst/'landings.csv',[e for e in events if e['seed'] in seeds])
        write(dst/'manifest.json',dict(sources={r['file']:r['source'] for r in a},forces={r['file']:digest(A/'forces'/r['file']) for r in a}))
    sample,ev,_=job((A/'movie.npz','release',A/'forces'))
    write(A/'sample.json',dict(trial=sample,events=ev))
    report.SEEDS=range(2097200,2097216);report.D=D;report.O=A;report.NAMES.update(base='P2.0.2 未保持站宽',release='P2.0.2 定版')
    report.FIELDS.extend([('late','末段小脚距着地次数，含收步',2),('jerk','关节急动度 RMS，rad/s³',2),('arm_jerk','右臂急动度 RMS，rad/s³',2),('lat_acc','质心横向加速度 RMS，m/s²',2),('end_width','撤手后两脚左右间距，cm',2)])
    report.report()
    p=D/'report.md'
    content=p.read_text(encoding='utf8').replace('## 常规留出结果','种子 2097200–2097215。未保持站宽列为同一训练策略的消融试验。小脚距指 50 Hz 触地日志中停车前后各 1 秒，前后脚距绝对值小于 9 cm。\n\n## 常规留出结果')
    p.write_text(content+'\n\n## 追加工况\n\n[六例高难度与四例负对照](../challenge/trials.csv)只测定版，未混入常规组。\n',encoding='utf8')
if __name__=='__main__':main()
