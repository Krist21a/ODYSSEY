from pilot206 import *
def eval6(job):
    c,tag,area=job
    path=R6/area/f"{c['seed']}_{tag}.npz"
    if path.exists():return json.loads(str(np.load(path)['result']))
    if tag=='P205' and not c.get('flat'):return balanced(c,dest=path)
    ch=read(R6/'choice.json')
    if tag!='P205': c={**ch['config'],**c}
    return run206(c,tag,seed=ch['seed'],dest=path)
def jobs(section):
    if section=='work':
        for i in range(2166100,2166200):
            for n in (['P205','P206','plan','imit'] if i<2166116 else ['P206']):yield scenario(i,'regular'),n,'traces'
    if section=='flat':
        for i in range(2165100,2165116):
            d,v=[(4.,.448),(8.,.448),(4.,.6),(4.,.8)][(i-2165100)//4]
            for n in (['P205','P206','plan','imit'] if v<.5 else ['P206']):yield flatcase(i,d,v),n,'flat'
    if section=='long':
        for i in range(2167100,2167200):
            c=flatcase(i,20.,.448)
            for n in (['P206','P205'] if i<2167104 else ['P206']):yield c,n,'long'
    if section=='factor':
        for i in range(2165200,2165204):
            for right in [False,True]:
                for sign in [-1,1]:
                    for arm in [False,True]:
                        c=dict(scenario(i,'regular'),right=right,side=.032*sign,noarm=not arm)
                        yield c,'P206',f'factor/{int(right)}_{sign}_{int(arm)}'
def assess(section,n):
    jj=list(jobs(section))
    put(R6/(section+'_protocol.json'),jj);rows=[]
    with ProcessPoolExecutor(n) as ex:
        for j,r in enumerate(ex.map(eval6,jj)):
            rows.append(r)
            if j%5==0 or len(rows)==len(jj):
                put(R6/(section+'.json'),rows);print(section,len(rows),sum(x['success'] for x in rows),sum(x['fall'] for x in rows),flush=True)
if __name__=='__main__':
    while not (R6/'choice.json').is_file():time.sleep(3)
    for section in sys.argv[2:]:assess(section,int(sys.argv[1]))
