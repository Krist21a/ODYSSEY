"""Frozen, paired evaluation on both the historical cases and new G1 scenarios."""
from measure import *
import csv, argparse

RUN=HERE/'run'
OUT=RUN/'eval'
PUSH=[('fixed','', 'fixed'),('latest','', 'ppo15'),('recover','','capture'),
      ('selector','','branches'),('selector','gates','step'),
      ('nostep','capture','nostep'),('balance','capture','adaptive')]
WALK=[('latest','','ppo15'),('gait','','manual'),('cadence','','prior'),
      ('cadence','stride','stride'),('move','turn','turn')]
TESTS=[(.16,0,'slow'),(.22,0,'straight'),(0,.35,'spinL'),(0,-.35,'spinR'),(.18,.35,'left'),(.18,-.35,'right')]

def samples():
    for i in range(24):
        yield 'old',dict(seed=900000+i,push=True),PUSH
    for i in range(64):
        yield 'random',dict(seed=954000+i,push=True),PUSH
    for i in range(8):
        yield 'quiet',dict(seed=954080+i,push=False),PUSH
    for d,ang in enumerate([180,0,90,-90,135,-135,45,-45]):
        for j,amp in enumerate([5,8,11,14]):
            for a in range(2):
                yield 'grid',force(956000+8*d+2*j+a,amp,ang,200,41+15*a),PUSH
    for i,(v,w,label) in enumerate(TESTS):
        for j in range(8):
            yield label,walk(958000+i*10+j,v,w,310,65,25),WALK

def one(request):
    group,case,models,dest=request
    rows=[]
    for mod,folder,tag in models:
        path='traces/'+group+'_'+str(case['seed'])+'_'+tag+'.npz'
        row=job((mod,load_param(folder),tag,case,group,Path(dest)/path if dest else ''))
        row['path']=path if dest else ''
        rows.append(row)
    return rows

def write(rows,directory):
    directory.mkdir(exist_ok=True,parents=True)
    (directory/'episodes.json').write_text(encode(rows),encoding='utf8')
    with (directory/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(fp,fieldnames=keys)
        writer.writeheader();writer.writerows(rows)
    print('TOTAL',len(rows),'rows',sum(r['n'] for r in rows),'steps')
    for group in dict.fromkeys(r['group'] for r in rows):
        print(group,end=' ')
        for model in dict.fromkeys(r['policy'] for r in rows if r['group']==group):
            batch=[r for r in rows if r['group']==group and r['policy']==model]
            print(model,sum(r['success'] for r in batch),'/',len(batch),'step',sum(r.get('step_ok',0) for r in batch),end=' | ')
        print(flush=True)

def check_dev():
    plans=[]
    for d,ang in enumerate([180,150,120,90,60,30,0,-30,-60,-90,-120,-150]):
        for j,mag in enumerate([4.5,6.,8.,10.,12.,14.,15.]):
            plans.append((str(ang), force(458219,mag,ang,200,39),PUSH[2:5],''))
    for i,(v,w,label) in enumerate(TESTS):
        for j in range(2):
            plans.append((label,walk(559010+j,v,w,310,65,25),WALK[1:],''))
    return plans

def run(dev=False,workers=9):
    if dev: plans=check_dev()
    else:
        if (OUT/'episodes.json').exists():raise FileExistsError('Keep the frozen preregistered set')
        (OUT/'traces').mkdir(exist_ok=True,parents=True)
        plans=[(g,s,m,str(OUT)) for g,s,m in samples()]
        (OUT/'cases.json').write_text(encode([(g,s,m) for g,s,m,_ in plans]),encoding='utf8')
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(one,plans)):
            rows.extend(result)
            if (i+1)%25==0: print(i+1,'/',len(plans),'sets',flush=True)
    write(rows,RUN/'dev' if dev else OUT)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    p.add_argument('--workers',type=int,default=9)
    a=p.parse_args()
    run(a.dev,a.workers)
