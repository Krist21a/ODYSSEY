"""Reopen the three saved Blender projects. Check animation, optical registration and packed resources."""
import bpy, sys, math, json, hashlib
from pathlib import Path
import numpy as np
from mathutils import Matrix,Vector,Quaternion
from bpy_extras.object_utils import world_to_camera_view
ROOT=Path(__file__).resolve().parents[1]
S=ROOT/'shot'
src=S/'camera.json'
frames=json.loads(src.read_text())['frames']
with np.load(ROOT/'source/takes.npz') as s:
    poses=s['body']; names=[r[1] for r in json.loads(str(s['links']))]
def unit(x):return x/np.linalg.norm(x)
def projection(row,pts):
    eye=np.asarray(row['eye'])
    a=unit(np.asarray(row['look'])-eye)
    right=unit(np.cross(a,row['up']));up=np.cross(right,a)
    f=402/math.tan(math.radians(row['vfov'])*.5)
    v=pts-eye
    return [960,402]+(v@np.stack([right,-up],1))*f/(v@a)[:,None]
out={'camera_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'scenes':[]}
for setname,start,end in [('Station',0,75),('Receiver',75,475),('Solitude',475,650)]:
    path=S/f'LastShift_{setname}.blend'
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
    s=bpy.context.scene
    assert (s.frame_start,s.frame_end)==(start+1,end)
    assert (s.render.resolution_x,s.render.resolution_y,s.render.fps,s.render.fps_base)==(1920,804,25,1.)
    camera=s.camera
    unpacked=[im.filepath for im in bpy.data.images if im.source=='FILE' and im.filepath and not im.packed_file]
    rig=[bpy.data.objects[n] for n in names] if start else []
    peak=rotmax=error=0.;count=0
    eyes=[]
    for i in range(start,end):
        s.frame_set(i+1)
        eyes.append(tuple(camera.location))
        if not rig:continue
        row=frames[i];q=Quaternion((0,0,1),row['yaw'])
        origin=Vector(row['origin'])
        assert camera.data.dof.use_dof == (i<275)
        assert not s.render.use_motion_blur
        for ob,t in zip(rig,poses[i]):
            peak=max(peak,(ob.location-(origin+q@Vector(t[:3]))).length)
            rotmax=max(rotmax,1-abs(ob.rotation_quaternion.dot(q@Quaternion(t[3:]))))
        if 275<=i<475:
            uv=np.array([tuple(world_to_camera_view(s,camera,m.matrix_world.translation)) for m in rig])
            xy=np.column_stack([uv[:,0]*1920,(1-uv[:,1])*804])
            want=projection(row,poses[i,:,:3])
            error=max(error,float(np.linalg.norm(xy-want,axis=1).max()));count+=35
    info=dict(set=setname,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),unpacked_image_paths=unpacked,
              frames=end-start,distinct_camera_positions=len(set(eyes)),body_samples=(end-start)*len(rig),
              peak_location_m=peak,peak_quaternion_cosine_error=rotmax,projection_samples=count,max_nominal_projection_error_px=error)
    print(info,flush=True)
    assert error<.03 and peak<.00002 and rotmax<1.e-5 and len(set(eyes))>=75
    out['scenes'].append(info)
(S/'playback_check.json').write_text(json.dumps(out,indent=2),encoding='utf8')
