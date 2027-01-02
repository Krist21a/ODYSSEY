"""Signed point distances for the visual meshes, excluding surface bevels and vent decals."""
import bpy,math,sys,json
from mathutils import Quaternion
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(F/'AfterTwelveYears.blend'),load_ui=False)
plan=json.loads((F/'layout.json').read_text(encoding='utf8'))
with np.load(F/'rig.npz') as z: poses=z['poses']
vertices=[]
for body in plan['links']:
    mesh=bpy.data.objects[body[1]].data.vertices
    v=np.empty((len(mesh),3),np.float32)
    mesh.foreach_get('co',v.reshape(-1))
    vertices.append(v.astype(float))
radii=np.array([np.linalg.norm(v,axis=1).max() for v in vertices])
res={}
for i,row in enumerate(poses):
    for j,a in enumerate(plan['scene']):
        if a['name'].startswith(('cab_vent','cab_lamp')):continue
        p=row[j+35]
        h=np.array(a['size'])
        R=np.array(Quaternion(p[3:]).to_matrix())
        cyl=h[2]==0
        abs_xyz=np.abs((row[:35,:3]-p[:3])@R)
        indices=np.where(np.all(abs_xyz<(np.array([h[0],h[0],h[1]]) if cyl else h)+radii[:,None]+.005,axis=1))[0]
        for k in indices:
            q=row[k];A=np.array(Quaternion(q[3:]).to_matrix())
            x=vertices[k]@(A.T@R)+(q[:3]-p[:3])@R
            signed=(np.maximum(np.hypot(x[:,0],x[:,1])-h[0],abs(x[:,2])-h[1]) if cyl else np.max(abs(x)-h,axis=1))
            d=float(np.min(signed)*1000)
            if d>.01:continue
            name=plan['links'][k][1]+' / '+a['name']
            entry=res.setdefault(name,dict(min_mm=0,frame=None,intersections=[]))
            if d<entry['min_mm']:entry.update(min_mm=d,frame=i)
            entry['intersections'].append([i,d,int(np.sum(signed<0))])
print({k:(d['min_mm'],d['frame'],len(d['intersections'])) for k,d in res.items()})
(F/'clearance.json').write_text(json.dumps(dict(frames=len(poses),visual_overlap=res,description='visual mesh vertices inside unrounded box/cylinder solids; no continuous CCD'),indent=1))
