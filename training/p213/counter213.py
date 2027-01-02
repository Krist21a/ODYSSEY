from run213 import *
from verify213 import audit13
def diagnostic(c):
    p=W13/'film'/(id13(c)+'_P213.npz')
    r=episode13(c,dest=p)
    t=read(W13/'test'/('new_'+id13(c)+'.json'))['result']
    for k in ('peak','impulse','contact','fall','success','duration'):assert r[k]==t[k]
    qa=audit13(p)
    return qa
if __name__=='__main__':
    items=[c for c in testset() if (c['seed'],c['gait'],c['condition']) in [(2533102,'P206','damping'),(2533103,'P204','locked'),(2533102,'P205','normal')]]
    with ProcessPoolExecutor(2) as w:put(W13/'failure_replay.json',list(w.map(diagnostic,items)))
