"""Check actual rendered surface triangles of the moving hand and arm against set dressing."""
import bpy,json,numpy as np
from mathutils.bvhtree import BVHTree
from pathlib import Path
F=Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(F/'AfterTwelveYears.blend'),load_ui=False)
scene=bpy.context.scene
layout=json.loads((F/'layout.json').read_text())
root=np.array(layout['origin'])
arm=[bpy.data.objects[n[1]] for n in layout['links'] if 'right_' in n[1] and any(s in n[1] for s in ('wrist','elbow','hand'))]
cab=bpy.data.collections['Service alcove / 12']
base={x['name'] for x in layout['scene']}
def mesh(o):
    ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m=ev.to_mesh()
    pts=np.empty((len(m.vertices),3),'f');m.vertices.foreach_get('co',pts.ravel())
    fs=[tuple(p.vertices) for p in m.polygons]
    ev.to_mesh_clear()
    return pts.astype(float),fs
def world(obj,v):
    m=np.asarray(obj.matrix_world)
    return v@m[:3,:3].T+(m[:3,3]-root)
def bvh(x,faces):return BVHTree.FromPolygons(x.tolist(),faces,epsilon=0.)
def touches(X,Y):return np.all((X[0]<=Y[1])&(Y[0]<=X[1]))
def bounds(x):return x.min(0),x.max(0)
scene.frame_set(420)
static=[];mov=[]
for ob in cab.objects:
    if ob.type not in ('CURVE','MESH') or ob.name in base:continue
    v,fs=mesh(ob)
    if not fs:continue
    if ob.parent:mov.append((ob,v,fs));continue
    x=world(ob,v);bb=bounds(x)
    if touches(bb,(np.array([-.38,-.32,.57]),np.array([.24,.22,1.25]))):static.append((ob,bb,bvh(x,fs)))
geoms=[(o,*mesh(o)) for o in arm]
out={}
for i in range(345,616):
    scene.frame_set(i+1)
    broad=[]
    for ob,v,fs in mov:
        X=world(ob,v);b=bounds(X)
        broad.append((ob,b,X,fs))
    for o,pts,faces in geoms:
        x=world(o,pts);bb=bounds(x);tree=None
        for ob,a,t in static:
            if touches(bb,a):
                if tree is None:tree=bvh(x,faces)
                if tree.overlap(t):out.setdefault(o.name+' / '+ob.name,[]).append(i)
        for ob,a,X,fs in broad:
            if touches(bb,a):
                if tree is None:tree=bvh(x,faces)
                if tree.overlap(bvh(X,fs)):out.setdefault(o.name+' / '+ob.name,[]).append(i)
print('Arm intersections',out,flush=True)
(F/'fit.json').write_text(json.dumps(dict(frames=[345,615],links=[o.name for o in arm],fixed=len(static),moving=len(mov),overlaps=out),indent=1))
