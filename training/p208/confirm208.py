from select208 import *
def additional():
    # Secondary, disjoint confirmation after original test. Include original strategy and kinetic alternatives.
    rows=data(O/'distance20.json')+data(O/'checktube20.json')
    specs={x['tag']:x['spec'] for x in rows if x['tag'] in ['e063','e027','t1_3']}
    # Development-only: re-evaluate in the low-friction tail and across distances.
    cs=[dict(case(2185100+i,.405,[4.,8.,13.][i%3]),mu=.46+.115*((i+3)%11)/10.) for i in range(24)]
    a=compare(specs,cs,'lowmu',10)
    best=max(a,key=lambda r:(-r['fall'],r['success'],r['grade']))
    spec=best['spec']
    publish('Balance',**spec)
    put(O/'secondary.json',dict(spec=spec,tag=best['tag'],sha256=hashlib.sha256((O/'Balance.npz').read_bytes()).hexdigest(),heldout=list(range(2186000,2186100))))
    print('Selected',best['tag'])
def reserved():
    cs=[case(2186000+i,.405,20.) for i in range(100)]
    run('Balance',cs,12,True)
if __name__=='__main__':
    if sys.argv[1]=='dev':additional()
    else:reserved()
