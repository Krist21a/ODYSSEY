from transfer213 import *
def check(i):
    a=Pilot(nominal(i),old_pre(i,'P206'))
    lines=[]
    for k in range(1,len(a.commands)):
        if k in (1,6,16,26,41,50,61,72,85,150,205,342,396):
            q=a.d.qpos;d=a.d;ctr=d.geom_xpos[a.feet].mean(1);support=feet_down(a.m,d,a.feet).any(1)
            lines.append([k,np.round(q[:7],3).tolist(),np.round(d.qvel[:5],3).tolist(),np.round(d.subtree_com[1,:2]-ctr[:,:2].mean(0),3).tolist(),support.tolist()])
        a.tick(adjust(a,k,a.commands[k]),a.phases[k])
        if fall(a.d.qpos):break
    return i,lines
if __name__=='__main__':jobs13(check,[2522602,2522606,2522601,2522600],'failures',2)
