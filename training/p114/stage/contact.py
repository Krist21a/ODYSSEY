"""Set registration audit. Transform the actual sole sphere positions into the film sets, query deck geometry."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).parent))
from grade import *
from mathutils import Vector,Matrix
import numpy as np
poses=np.load(BASE/'shot/independent.npz')
camera=json.loads((BASE/'shot/camera.json').read_text())['frames']
report={}
for name in ('Receiver','Solitude'):
    bpy.ops.wm.open_mainfile(filepath=str(P/(name+'.blend')))
    s=bpy.context.scene
    for ob in s.objects:
        if any(c.name.startswith("00 ") for c in ob.users_collection) or ob.display_type=='WIRE':ob.hide_viewport=True
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    for a,b in ([(75,175),(175,275),(275,475)] if name=='Receiver' else [(475,650)]):
        o=camera[a]
        R=Matrix.Rotation(o['yaw'],3,'Z')
        B=Vector(o['origin'])
        diffs=[];misc=[]
        for i in range(a,b):
            for j,p in enumerate(poses['feet'][i]):
                pos=B+R@Vector(p)
                ok,q,_,_,obj,_=s.ray_cast(deps,Vector((pos.x,pos.y,.28)),(0,0,-1),distance=.7)
                if not ok:raise ValueError(i)
                delta=float(q.z-B.z)
                diffs.append(delta)
                if abs(delta)>.003:misc.append([i,j,obj.name,round(delta,5)])
        report[str(a)]=dict(samples=len(diffs),max_abs_mm=1000*max(map(abs,diffs)),outside=misc)
        print(a,len(diffs),min(diffs),max(diffs),len(misc),misc[:4],flush=True)
(BASE/'shot/deck.json').write_text(json.dumps(report,indent=1),encoding='utf8')
