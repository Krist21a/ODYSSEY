"""Render the whole physical recording with the matching three-dimensional fixture and exact camera."""
import os,sys,math,time,argparse
from pathlib import Path
F=Path(__file__).resolve().parent;T=F.parents[1]
sys.path[:0]=[str(F),str(T/'p114/stage')]
from grade import camera_options
from setlight import *
from bpy_extras.object_utils import world_to_camera_view
p=argparse.ArgumentParser()
p.add_argument('--frames');p.add_argument('--first',type=int,default=0);p.add_argument('--last',type=int,default=624)
p.add_argument('--bake',action='store_true');p.add_argument('--final',action='store_true')
p.add_argument('--width',type=int,default=1920);p.add_argument('--spp',type=int,default=5);p.add_argument('--replace',action='store_true')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
bpy.ops.wm.open_mainfile(filepath=str(T.parent/'ASTERIA/blender/Solitude.blend'),load_ui=False)
s=bpy.context.scene;cam=s.camera;cam.rotation_mode='QUATERNION';s.frame_start=1;s.frame_end=625
s.name='ASTERIA / FIRST LIGHT';s.render.fps_base=1.
camera_options(s,a.width,a.spp)
s.view_settings.exposure=-.79
s.cycles.max_bounces=3
s.cycles.volume_max_steps=20
s.render.filepath='//frames/'
cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.
cam.data.clip_start=.025;cam.data.clip_end=550000.
cam.data.shift_x=cam.data.shift_y=0.;cam.data.dof.use_dof=False
col=next(c for c in bpy.data.collections if c.name.startswith('00 '))
robot=[col.objects[row[1]] for row in META['links']]
col.name='00 / G1 / recorded trial'
prop,glow=build(s)
parts=robot+prop
for o in parts:
    assert o.parent is None
    o.rotation_mode='QUATERNION'
with np.load(F/'rig.npz') as data:
    pose=np.concatenate([data['body'],data['props']],axis=1)
    on=data['power']
assert len(parts)==pose.shape[1] and int(np.argmax(on))==META['power_frame']
folder=F/('frames' if a.final else 'preview');folder.mkdir(exist_ok=True)
indices=list(map(int,a.frames.split(','))) if a.frames else range(a.first,a.last+1)
start=time.perf_counter()
def frame(i):
    for ob,z in zip(parts,pose[i]):
        ob.location=ORG+Vector(z[:3]);ob.rotation_quaternion=Quaternion(z[3:])
    c=META['frames'][i]
    cam.location=ORG+Vector(c['eye'])
    cam.rotation_quaternion=(Vector(c['look'])-Vector(c['eye'])).to_track_quat('-Z','Y')
    cam.data.lens=36.*804./1920./(2*math.tan(math.radians(c['vfov']*.5)))
    glow(i,on[i],a.bake)
    if a.bake:
        for ob in [*parts,cam]:
            ob.keyframe_insert('location',frame=i+1);ob.keyframe_insert('rotation_quaternion',frame=i+1)
        cam.data.keyframe_insert('lens',frame=i+1)
    bpy.context.view_layer.update()
for i in indices:
    dst=folder/f'{i:04d}.png'
    if a.final and (311<=i<360 or (dst.exists() and not a.replace)):continue
    frame(i)
    if a.bake:continue
    if not a.final:
        xy=[list(world_to_camera_view(s,cam,o.location)) for o in parts]
        (folder/f'{i:04d}.json').write_text(json.dumps(xy))
    tmp=dst.with_suffix('.part.png');s.render.filepath=str(tmp)
    bpy.ops.render.render(write_still=True);os.replace(tmp,dst)
    if i%15==0 or not a.final:print('render',i,round(time.perf_counter()-start,1),flush=True)
if a.bake:
    for action in bpy.data.actions:
        for fc in action.fcurves:
            for k in fc.keyframe_points:k.interpolation='CONSTANT'
    s.frame_set(1)
    s['Source']='P1.15 x P2.0 / measured qpos, 50 Hz every second sample / '+META['source_sha256']
    s['Restoration event s']=META['power_time']
    for i,n in [(0,'Approach'),(106,'Dock'),(228,'Hatch and switch'),(293,'Simulation'),(357,'Power confirmed'),(402,'Terrace')]:s.timeline_markers.new(n,frame=i+1)
    bpy.ops.wm.save_as_mainfile(filepath=str(F/'FirstLight.blend'),compress=True)
    print('Baked',len(parts),'meshes',flush=True)
