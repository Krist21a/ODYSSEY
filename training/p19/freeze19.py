"""Development-only selection for the entire P1.9 suite. No test imports."""
from dev19 import *
import release19,transfer19
def freeze(workers):
    a=np.load(RUN/'strideA/best.npy')
    b=np.load(RUN/'strideB/best.npy')
    c=np.load(RUN/'strideB/mean.npy')
    slim=b.copy();slim[12]-=.012;slim[0]+=.009
    choices={'A':('stride',a),'Acoord':('paired',a),'B':('joint',b),'mean':('joint',c),'narrow':('joint',slim)}
    candidate={'p18':('p18',None)}
    candidate.update({k:(release19.Controller,v) for k,v in choices.items()})
    folder=RUN/'selection'
    stats=compare(candidate,folder,32,workers)
    def ranking(row):
        scale=row['episodes']
        return (10.*row['alive']/scale+6.*row['precise']/scale+row['score']*.66
          -.091*row['path_mean_cm']-.15*row['pose_deg']-.002*row['slip_mm']
          -.009*abs(row['cadence']-108.)-.00074*row['switch_jerk'])
    rank={k:ranking(stats[k]) for k in choices}
    name=max(rank,key=rank.get)
    family,array=choices[name]
    np.savez(RUN/'policy.npz',family=family,parameters=array)
    save(folder/'choice.json',dict(name=name,family=family,value=rank,sha256=digest(RUN/'policy.npz'),
         candidates={k:v[1].tolist() for k,v in choices.items()}))
    print('Release',name,rank)
if __name__=='__main__':
    freeze(int(sys.argv[1]) if len(sys.argv)>1 else 10)
