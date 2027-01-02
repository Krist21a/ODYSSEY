"""Independent registration search."""
from pathlib import Path
import sys,math,json
sys.path.insert(0,str(Path(__file__).parent))
from rig114 import *
from mathutils import Matrix
with np.load(BASE/'source/takes.npz') as z:
    feet=z['feet'];low=z['low'];ct=z['contact'];body=z['body'];links=json.loads(str(z['links']))
rows=json.loads((BASE/'shot/camera.json').read_text(encoding='utf8'))['frames']
report={}
for name,lo,hi in [('Receiver',75,175),('Receiver',175,275),('Receiver',275,475),('Solitude',475,650)]:
    bpy.ops.wm.open_mainfile(filepath=str(ASSETS.parents[2]/'blender'/(name+'.blend')),load_ui=False)
    s=bpy.context.scene
    for ob in list(s.objects):
        if any(c.name.startswith('00 ') for c in ob.users_collection) or ob.display_type=='WIRE':ob.hide_viewport=True
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    base=rows[lo];o=np.array(base['origin']);z=o[2];a=base['yaw']
    A=np.array(Matrix.Rotation(a,3,'Z'))
    pads=[]
    for foot in ('left','right'):
        i=next(i for i,t in enumerate(links) if t[1]==foot+'_ankle_roll_link')
        for u in body[lo:hi,i]:
            m=np.array(Quaternion(u[3:]).to_matrix())
            pads.append(np.array([[-.05,.025,-.03],[-.05,-.025,-.03],[.12,.03,-.03],[.12,-.03,-.03]])@m.T+u[:3])
    centers=feet[lo:hi].reshape(-1,3)@A.T+o;pts=np.reshape(pads,(-1,3))@A.T+o
    def find(x,y):
        hit,p,_,_,ob,_=s.ray_cast(deps,(x,y,.28),(0,0,-1),distance=.68)
        return (abs(p.z-z),ob.name) if hit else (99.,'nothing')
    P=np.vstack([centers,pts])
    u0=P[:,:2].min(0)-.02
    xy=np.unique(np.rint((P[:,:2]-u0)/.016).astype(int),axis=0)
    cache={}
    def cost(dx,dy,upper):
        n=0
        for i,j in xy:
            k=i+dx,j+dy
            if k not in cache:cache[k]=find(u0[0]+k[0]*.016,u0[1]+k[1]*.016)[0]
            if cache[k]>.003:
                n+=1
                if n>upper:return n
        return n
    print(name,'points',len(xy),o.tolist(),flush=True)
    best=(10000,0,0)
    n=0
    def exact(v,vx,vy):
        r=[find(x+vx,y+vy) for x,y,z0 in v]
        return int(sum(d>.003 for d,_ in r)),float(max(d for d,_ in r)),set(o for d,o in r if d>.003)
    c=exact(centers,0,0);p=exact(pts,0,0)
    print(lo,'as placed',c,p,flush=True)
    if '--audit' in sys.argv:
        report[str(lo)]=dict(origin=o.tolist(),yaw=a,centers=len(centers),pads=len(pts),err_centers_mm=1000*c[1],err_pads_mm=1000*p[1],outside_centers=c[0],outside_pads=p[0],objects=sorted(c[2]|p[2]))
        continue
    if not (c[0] or p[0]):continue
    for d,k,l in sorted((i*i+j*j,i,j) for i in range(-28,29) for j in range(-28,29)):
        score=cost(k,l,min(best[0],6))
        if score<best[0]:
            best=score,k,l
            print('candidate',best,flush=True)
        if score>1:continue
        dx,dy=round(k*.016,5),round(l*.016,5)
        c=exact(centers,dx,dy);p=exact(pts,dx,dy)
        if c[0]==0 and p[0]==0:
            print(name,'offset',dx,dy,'centers',c,'foot pads',p,flush=True)
            n+=1
            if n>=3:break
    print(name,'finished',best,flush=True)
if '--audit' in sys.argv:(BASE/'stage/rig_deck.json').write_text(json.dumps(report,indent=2),encoding='utf8')
