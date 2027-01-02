"""Re-open the packed .blend and compare G1, cabinet and power with the recorded trajectories."""
from pathlib import Path
import bpy,sys,hashlib,math,json,numpy as np
from mathutils import Vector,Quaternion
F=Path(__file__).resolve().parent
P=json.loads((F/'plan.json').read_text())
B=F/'FirstLight.blend'
bpy.ops.wm.open_mainfile(filepath=str(B),load_ui=False)
s=bpy.context.scene;cam=s.camera
import functools
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with np.load(F/'rig.npz') as z:
    pos=np.concatenate((z['body'],z['props']),axis=1)
    power=z['power']
with np.load(F/'take.npz') as z:
    feet=z['feet'][::2][:-1]
    assert np.array_equal(z['power2'][:-1:20,1],power)
objects=[bpy.data.objects[k] for k in [p[1] for p in P['links']]+[u['name'] for u in P['scene']]]
assert len(objects)==62
O=np.array(P['origin'])
def energy(n):return bpy.data.materials[n].node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value
signals=['Mains indicator','Backlight','First bus']+[f'District {k}' for k in range(6)]
first={n:None for n in signals}
def unit(v):return v/np.linalg.norm(v)
def proj(p,eye,fw,rt,up,f):
    xyz=p-eye
    return [960,402]+(xyz@np.stack([rt,-up],1))*f/(xyz@fw)[:,None]
err=worst=coord=0.
for i,(o,row) in enumerate(zip(pos,P['frames'],strict=True)):
    s.frame_set(i+1)
    for n in signals:
        if energy(n)>.01 and first[n] is None:first[n]=i
        if not power[i]:assert energy(n)<.001,(i,n)
    assert (energy(signals[0])>0)==power[i]
    p=np.array([list(k.matrix_world.translation) for k in objects])-O
    q=np.array([list(k.rotation_quaternion) for k in objects])
    err=max(err,float(np.max(np.abs(o[:,:3]-p))))
    worst=max(worst,float((1-np.abs((q*o[:,3:]).sum(axis=1))).max()))
    if 228<=i<402:
        mat=np.array(cam.matrix_world);eye=np.array(row['eye']);fw=unit(np.array(row['look'])-eye);rt=unit(np.cross(fw,row['up']))
        pred=proj(o[:,:3],eye,fw,rt,np.cross(rt,fw),402/math.tan(math.radians(row['vfov']*.5)))
        actual=proj(p,mat[:3,3]-O,-mat[:3,2],mat[:3,0],mat[:3,1],1920*cam.data.lens/36.)
        coord=max(coord,float(np.max(np.linalg.norm(actual-pred,axis=1))))
assert first[signals[0]]==P['power_frame'] and all(k is not None for k in first.values())
assert err<.00001 and worst<.00001 and coord<.03
for ob in s.objects:
    if any(c.name.startswith('00 /') for c in ob.users_collection) or ob.display_type=='WIRE':ob.hide_viewport=True
bpy.context.view_layer.update()
dg=bpy.context.evaluated_depsgraph_get()
hits={};errors=[]
for i,pts in enumerate(feet):
    for xyz in pts.reshape(-1,3):
        p=xyz+O
        ok,x,_,_,ob,_=s.ray_cast(dg,(p[0],p[1],.18),(0,0,-1),distance=.35)
        if not ok:raise ValueError(i)
        errors.append(abs(x.z-O[2]))
        if abs(x.z-O[2])>.003:hits.setdefault(ob.name,[]).append(i)
res=dict(scene=digest(B),source=P['source_sha256'],plan=digest(F/'plan.json'),pose_count=625*len(objects),
    pivot_error_mm=err*1000,orientation_cos_error=worst,max_pivot_px=coord,check_points=174*len(objects),
    power_on=P['power_time'],lights=first,foot_rays=len(errors),deck_max_mm=max(errors)*1000,
    deck_hits={k:list(sorted(set(v))) for k,v in hits.items()},
    unpacked_images=[im.filepath for im in bpy.data.images if im.source=='FILE' and im.filepath and not im.packed_file])
print(res,flush=True)
(F/'registered.json').write_text(json.dumps(res,indent=2),encoding='utf8')
