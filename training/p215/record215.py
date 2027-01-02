from fit215 import *
import hashlib
def full(p,case=SCENE):
    return Record(case,True).walk().play(command(p))
def write(key,p):
    a=full(p);q=summary(a);print(q)
    path=RUN/(key+'.npz')
    a.store(path)
    b=dict(parameters=p.tolist(),report=q,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (RUN/(key+'.json')).write_text(json.dumps(b,indent=1))
    return q
if __name__=='__main__':
    data=sorted(json.loads((RUN/'contact.json').read_text()),key=lambda r:r['score'],reverse=True)
    best=[row for row in data if row['r']['pwr'] and row['r']['through'][0]>=24 and row['r']['center'][0]>=40 and row['r']['side']==0 and row['r']['imp']<2.47 and row['r']['five']>=40]
    j=int(sys.argv[1]) if len(sys.argv)>1 else 0
    picked=(best or data)[j]
    print('qualified',len(best),picked['epoch'],picked['score'])
    p=np.array(picked['p']);print(p)
    write(sys.argv[2] if len(sys.argv)>2 else 'take',p)
