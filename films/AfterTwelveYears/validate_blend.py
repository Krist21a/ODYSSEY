"""Read the baked file from a different location. Deliberately do not import the set builder."""
import bpy,math,sys,os,json,hashlib
import numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion
F=Path(__file__).resolve().parent
file=Path(sys.argv[sys.argv.index('--')+1]).resolve()
def read(p):return json.loads((F/p).read_text(encoding='utf8'))
bpy.ops.wm.open_mainfile(filepath=str(file),load_ui=False)
s=bpy.context.scene;plan=read('plan.json');layout=read('layout.json')
with np.load(F/'rig.npz') as a:pose=a['poses'];power=a['power']
assert s.frame_start==1 and s.frame_end==740 and s.render.fps==25
assert s.render.resolution_x==1920 and s.render.resolution_y==804
assert s.render.resolution_percentage==100
mats=[bpy.data.materials[n].node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'] for n in ['Mains indicator','Low platform guide 0','Low platform guide 5']]
robot=[bpy.data.objects[r[1]] for r in layout['links']]
props=[bpy.data.objects[r['name']] for r in layout['scene']]
origin=np.array(layout['origin']);objs=robot+props;mx=np.zeros(4);lamps=[];cams=[];verts=[]
for o in robot:
    v=np.empty((len(o.data.vertices),3),dtype='f');o.data.vertices.foreach_get('co',v.reshape(-1));verts.append(v.astype(float))
    assert not o.modifiers and np.allclose(o.scale[:],1.)
missing=[im.name for im in bpy.data.images if im.source=='FILE' and not im.packed_file and not Path(bpy.path.abspath(im.filepath)).exists()]
assert not missing and not bpy.data.libraries
zones=[o for o in s.objects if o.type=='MESH' and any(o.name.startswith(k) for k in ['Unclaimed luggage','Rail garden','Canopy column','Six empty seats','Drain grate'])]
mind=1.;cor=[];rmax=0.;align=[]
for i,c in enumerate(plan['frames']):
    s.frame_set(i+1)
    mats3=np.array([o.matrix_world for o in objs])
    ref=np.array([Quaternion(r[3:]).to_matrix() for r in pose[i]])
    m=np.array(s.camera.matrix_world)
    cam=np.array((Vector(c['look'])-Vector(c['eye'])).to_track_quat('-Z','Y').to_matrix())
    mx=np.maximum(mx,[np.max(abs(mats3[:,:3,3]-origin-pose[i,:,:3])),np.max(abs(mats3[:,:3,:3]-ref)),np.max(abs(m[:3,3]-origin-c['eye'])),np.max(abs(m[:3,:3]-cam))])
    assert abs(s.camera.data.lens-c['lens'])<1e-4
    lamps.append([x.default_value for x in mats])
    cams.append(dict(i=i,matrix=m.tolist(),lens=s.camera.data.lens))
    for j,o in enumerate(robot):
        if 'ankle_roll' not in o.name:continue
        h=verts[j]@mats3[j,2,:3]+mats3[j,2,3]
        mind=min(mind,float(h.min()))
    if 420<=i<=532:
        # Project a deterministic sample of surface vertices of all 35 G1 meshes.
        gap=0.
        focal=1920*c['lens']/36
        for j,points in enumerate(verts):
            v=points[::max(1,len(points)//120)]
            b=(v@mats3[j,:3,:3].T+mats3[j,:3,3]-m[:3,3])@m[:3,:3]
            src=(v@ref[j].T+pose[i,j,:3]-c['eye'])@cam
            keep=(src[:,2]<-.025)&(abs(src[:,0])*focal<=-960*src[:,2])&(abs(src[:,1])*focal<=-402*src[:,2])
            if np.any(keep):
                diff=np.linalg.norm(b[keep,:2]/b[keep,2:]-src[keep,:2]/src[keep,2:],axis=1)*focal
                gap=max(gap,float(diff.max()))
        align.append(gap)
    if i%150==0:print(i,mx,flush=True)
assert mx.max()<1e-4 and max(align)<.1
first=[int(np.argmax(k>0)) for k in np.array(lamps).T]
assert first[0]==plan['power_frame'] and first[2]>first[1]>first[0]
report=dict(name=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),frames=len(pose),meshes=len(objs),missing=missing,packed=[im.name for im in bpy.data.images if im.packed_file],errors=mx.tolist(),pilot_and_banks=first,visual_foot_min_z_m=mind,sweep_vertex_max_px=max(align),per_frame=align)
(F/'camera.json').write_text(json.dumps(cams),encoding='utf8')
(F/'blend_check.json').write_text(json.dumps(report,indent=1),encoding='utf8')
print('Readback',first,mx,mind,max(align),missing)
