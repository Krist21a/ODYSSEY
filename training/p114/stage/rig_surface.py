"""Check above-deck set triangles for contacts with G1 meshes at displayed instants.
Does not simulate, check self contact or test between samples. Evaluated viewport geometry only.
"""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from rig114 import BASE,bpy,np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
from mathutils.geometry import intersect_ray_tri

def triangles(mesh):
    mesh.calc_loop_triangles()
    v=np.empty(len(mesh.vertices)*3,dtype=np.float32)
    t=np.empty(len(mesh.loop_triangles)*3,dtype=np.int32)
    mesh.vertices.foreach_get('co',v)
    mesh.loop_triangles.foreach_get('vertices',t)
    return v.reshape(-1,3),t.reshape(-1,3)

def applies(a,b,c,d):
    return ((a<=d)&(b>=c)).all(axis=-1)

def transform(v,m):
    return v@m[:3,:3].T+m[:3,3]

def intersection_points(set_triangle,robot_triangle):
    a,b=map(lambda tri:list(map(Vector,tri)),(set_triangle,robot_triangle))
    for face,other in [(a,b),(b,a)]:
        for i,p in enumerate(face):
            d=face[i-1]-p
            if d.length<1.e-7:continue
            hit=intersect_ray_tri(*other,d,p,True)
            if hit is not None and (hit-p).length<=d.length+1.e-6:
                yield hit

def scene_parts(scene,lo,hi,rows):
    path=BASE/'shot'/f'LastShift_{scene}.blend'
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
    if '--dress' in sys.argv:
        from rig_dress import dress
        dress(scene)
    s=bpy.context.scene
    group=next(c for c in bpy.data.collections if c.name.startswith('00 '))
    objects=list(group.objects)
    corners=np.array([np.array(o.bound_box) for o in objects])
    matrices=[]
    for f in range(lo,hi):
        s.frame_set(f+1)
        matrices.append(np.array([np.asarray(o.matrix_world) for o in objects]))
    matrices=np.array(matrices)
    verts=corners@matrices[:,:,:3,:3].transpose(0,1,3,2)+matrices[:,:,:3,3][:,:,None,:]
    bounds=verts.min(axis=2)-1.e-5,verts.max(axis=2)+1.e-5
    dg=bpy.context.evaluated_depsgraph_get()
    results=[]
    trees={};origins={}
    for a,b in [(75,175),(175,275),(275,475),(475,650)]:
        if a<lo or b>hi:continue
        lower,upper=(v[a-lo:b-lo] for v in bounds)
        deck=rows[a]['origin'][2]
        mi,ma=lower.min(axis=(0,1)),upper.max(axis=(0,1))
        mi[2]=deck+.0001
        count=tests=0
        hits={};features={};samples={}
        for inst in dg.object_instances:
            ob=inst.object
            if ob.type not in ('MESH','CURVE','SURFACE','FONT') or ob.hide_render or ob.original in objects:continue
            m=np.asarray(inst.matrix_world)
            box=transform(np.asarray(ob.bound_box),m)
            if not applies(mi,ma,box.min(axis=0),box.max(axis=0)):continue
            mesh=ob.to_mesh()
            if not mesh:continue
            try:
                v,t=triangles(mesh)
                if not len(t):continue
                V=transform(v,m)[t]
            finally:ob.to_mesh_clear()
            V=V[applies(mi,ma,V.min(axis=1),V.max(axis=1))]
            if not len(V):continue
            count+=len(V)
            tri_a,tri_b=V.min(axis=1),V.max(axis=1)
            possible=applies(lower,upper,tri_a.min(axis=0),tri_b.max(axis=0))
            for f,j in zip(*np.where(possible)):
                front=V[applies(lower[f,j],upper[f,j],tri_a,tri_b)]
                if not len(front):continue
                if j not in trees:
                    xy,tf=triangles(objects[j].data)
                    trees[j]=BVHTree.FromPolygons(xy.tolist(),tf.tolist(),all_triangles=True)
                    origins[j]=xy[tf]
                M=matrices[a-lo+f,j]
                view=(front.reshape(-1,3)-M[:3,3])@M[:3,:3]
                test=BVHTree.FromPolygons(view.tolist(),np.arange(len(view)).reshape(-1,3).tolist(),all_triangles=True)
                tests+=1
                pairs=trees[j].overlap(test)
                if pairs:
                    key=ob.name,objects[j].name
                    hits.setdefault(key,[]).append(int(f+a))
                    features.setdefault(key,[]).append(front[np.unique(np.asarray(pairs)[:,1])])
                    sample=[u for ii,kk in pairs for u in intersection_points(view.reshape(-1,3,3)[kk],origins[j][ii])]
                    if sample:samples[int(f+a),key]=transform(np.asarray(sample),M)
        onscreen={k:[] for k in hits}
        exposed={k:[] for k in hits}
        for (f,key),points in sorted(samples.items()):
            s.frame_set(f+1)
            cam=s.camera
            c=np.asarray(cam.matrix_world)
            coords=(points-c[:3,3])@c[:3,:3]
            xy=-coords[:,:2]/coords[:,2,None]*(1920*cam.data.lens/cam.data.sensor_width)
            inside=((np.abs(xy)<[960,402]).all(axis=1))&(coords[:,2]<0)
            if not np.any(inside):continue
            onscreen[key].append(f)
            for p in points[inside]:
                delta=Vector(p-c[:3,3])
                if not s.ray_cast(dg,Vector(c[:3,3]),delta.normalized(),distance=delta.length-.0005)[0]:
                    exposed[key].append(f);break
        def feature(key):
            V=np.concatenate(features[key])
            heights=V[:,:,2]-deck
            size=np.ptp(V,axis=1)
            return dict(min_z_mm=1000*heights.min(),max_z_mm=1000*heights.max(),max_xyz_extent_mm=(1000*size.max(axis=0)).tolist())
        result=dict(first=a,last=b-1,above_deck_triangles_in_shot_bounds=count,triangle_pair_sets_tested=tests,
                    overlaps=[dict(prop=p,link=t,frames=fs,in_frame=onscreen[p,t],line_of_sight_at_0_5_mm=exposed[p,t],intersecting_triangles=feature((p,t))) for (p,t),fs in hits.items()])
        results.append(result)
        print(a,count,tests,[(k,len(i),len(onscreen[k]),len(exposed[k])) for k,i in hits.items()],flush=True)
    return dict(baked_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),shots=results)

path=BASE/'shot/camera.json'
rows=json.loads(path.read_text('utf8'))['frames']
out=dict(camera_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),min_above_deck_mm=.1)
for scene,lo,hi in [('Receiver',75,475),('Solitude',475,650)]:
    out[scene]=scene_parts(scene,lo,hi,rows)
if '--dress' not in sys.argv:
    (BASE/'stage/rig_surface.json').write_text(json.dumps(out,indent=2),encoding='utf8')
