"""Segment and sightline audit of set geometry. This is not a collision simulation."""
from pathlib import Path
import sys,math,json,hashlib
sys.path.insert(0,str(Path(__file__).parent))
from rig114 import *
from mathutils import Matrix,Vector
with np.load(BASE/'source/takes.npz') as z:
    body=z['body'];links=json.loads(str(z['links']))
path=BASE/'shot/camera.json'
rows=json.loads(path.read_text(encoding='utf8'))['frames']
result=dict(camera_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),tests={})
for name,windows in [('Receiver',[(75,175),(175,275),(275,475)]),('Solitude',[(475,650)])]:
    bpy.ops.wm.open_mainfile(filepath=str(ASSETS.parents[2]/'blender'/(name+'.blend')),load_ui=False)
    s=bpy.context.scene
    for ob in list(s.objects):
        if any(c.name.startswith('00 ') for c in ob.users_collection) or ob.display_type=='WIRE' or ob.hide_render:ob.hide_viewport=True
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    def hit(p,q):
        pq=q-p
        if pq.length<=1.e-7:return
        flag,v,n,j,obj,transform=s.ray_cast(deps,p,pq.normalized(),distance=pq.length)
        if flag:return obj.name
    for lo,hi in windows:
        obs=[];sight=[];tested=0
        for f in range(lo,hi):
            base=rows[f];A=Matrix.Rotation(base['yaw'],3,'Z');O=Vector(base['origin'])
            P={k[1]:O+A@Vector(v[:3]) for k,v in zip(links,body[f])}
            R={k[1]:A@Quaternion(v[3:]).to_matrix() for k,v in zip(links,body[f])}
            eye=O+A@Vector(base['eye'])
            neck=P['torso_link']+R['torso_link']@Vector((0,0,.232))
            head=P['head_link']+R['head_link']@Vector((0,0,.375))
            for target,t in [(neck,'neck'),(head,'head'),(P['pelvis'],'pelvis')]:
                obj=hit(eye,target)
                if obj:sight.append((f,t,obj))
            paths=[('spine',[P['pelvis'],neck,head])]
            for side in ['left_','right_']:
                paths.append((side+'arm',[neck]+[P[side+k] for k in ['shoulder_pitch_link','elbow_link','wrist_roll_link','rubber_hand']]))
                paths.append((side+'leg',[P['pelvis']]+[P[side+k] for k in ['hip_roll_link','knee_link','ankle_roll_link']]))
            for key,line in paths:
                for p,q in zip(line,line[1:]):
                    obj=hit(p,q);tested+=1
                    if obj:obs.append((f,key,obj))
        def collapse(a):
            out=[]
            for k in sorted(set((p,obj) for _,p,obj in a)):
                t=[i for i,p,obj in a if (p,obj)==k]
                out.append(dict(part=k[0],object=k[1],hits=len(t),first=min(t),last=max(t)))
            return out
        summary=dict(centerline_segments=tested,centerline_intersections=collapse(obs),sightline_probes=3*(hi-lo),sightline_intersections=collapse(sight))
        print(lo,summary,flush=True)
        result['tests'][str(lo)]=summary
(BASE/'stage/rig_clearance.json').write_text(json.dumps(result,indent=2),encoding='utf8')
