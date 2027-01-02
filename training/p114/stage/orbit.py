"""Camera in the actual 3-D Station scene, with the packed terrestrial texture."""
import sys,math,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from grade import *
from mathutils import Matrix,Vector,Quaternion
bpy.ops.wm.open_mainfile(filepath=str(P/'Station.blend'))
s=bpy.context.scene;cam=s.camera
camera_options(s,1920,8)
base=cam.location.copy();initial=cam.rotation_euler.to_quaternion()
cam.rotation_mode='QUATERNION'
s.view_settings.exposure=-.43
def set_pose(f):
    u=f/74.
    angle=.062-.115*u
    R=Matrix.Rotation(angle,3,'Z')
    cam.location=R@base*(1.065-.111*u)+Vector((0.,0.,480.-690.*u))
    cam.rotation_quaternion=R.to_quaternion()@initial@Quaternion((0,1,0),-.038+.047*u)@Quaternion((1,0,0),-.024+.039*u)@Quaternion((0,0,1),-.059+.046*u)
    cam.data.lens=45.+3.25*u
    bpy.context.view_layer.update()
real='--full' in sys.argv
bake='--bake' in sys.argv
folder=BASE/'shot'/('frames' if real else 'preview')
folder.mkdir(exist_ok=True,parents=True)
a=time.perf_counter()
for i in (range(75) if (real or bake) else [0,37,74]):
    dest=folder/f'{i:04}.png'
    if real and not bake and dest.exists():continue
    set_pose(i)
    if bake:
        for prop in ['location','rotation_quaternion']:cam.keyframe_insert(prop,frame=i+1)
        cam.data.keyframe_insert('lens',frame=i+1)
        continue
    s.render.filepath=str(dest)
    bpy.ops.render.render(write_still=True)
    if i%10==0 or not real:print('station',i,round(time.perf_counter()-a,2),flush=True)
if bake:
    s.frame_start=1;s.frame_end=75;s.frame_set(1);s.render.fps_base=1.
    s.render.filepath='//replay/'
    s.timeline_markers.new('Year twelve',frame=1)
    bpy.ops.wm.save_as_mainfile(filepath=str(BASE/'shot/LastShift_Station.blend'),compress=True)
