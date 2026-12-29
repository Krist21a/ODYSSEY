"""Blender 4.5 LTS headless generation, keyframe validation and Cycles previews."""
import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from ody import *
from dock import build_bay
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
device()
rigs=build_robot()
cams=build_bay()
scene.name='ASTERIA   /   CARGO-03'
scene.camera=cams['Bay']
for label,frame in [('01 Stand',1),('02 Ready',46),('03 Inspect',88),('04 Offer',143),('05 Retract',198),('06 Stand',241)]:
    scene.timeline_markers.new(label,frame=frame)
scene.frame_set(49)
scene.render.filepath='//../work/frames/ODY_'
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':
        sp=area.spaces.active;sp.region_3d.view_perspective='CAMERA';sp.region_3d.view_camera_zoom=10
        sp.overlay.show_overlays=False
        sp.shading.color_type='MATERIAL';sp.shading.show_cavity=True;sp.shading.cavity_type='WORLD'
        sp.clip_start=.01;sp.clip_end=600
scene['Provenance']='Ten seconds of free-base G1 PD control at 500 Hz resampled to 25 fps. No training. The camera bay is presentation geometry only.'
scene['Credit']='G1 mechanical meshes © Unitree Robotics via MuJoCo Menagerie, BSD-3-Clause. Earth surface NASA GSFC SVS (Blue Marble); synthetic atmosphere and clouds.'
for title,src in [('G1 LICENSE','assets/unitree_g1/LICENSE'),('EARTH SOURCE','assets/earth_source.txt')]:
    bpy.data.texts.new(title).write((ROOT/src).read_text(encoding='utf-8-sig'))
bpy.data.texts.new('START HERE').write('ASTERIA / CARGO 03   •   ODY-01A\n\nPlay 1–251 at 25 fps. Six timeline markers map the 10 s rehearsal. Each G1 body has its own world-space position and quaternion tracks. Meshes are parented to the corresponding transforms. Use Scene Properties > Camera to switch views. Render with F12. The packed map and procedural materials need no external plugin.\n\nThe crate, exterior and mechanisms are visual scenery. No load is being supported. No trained policy is active.\n')
scene.render.use_persistent_data=True
scene.cycles.denoiser='OPTIX' if scene.cycles.device=='GPU' else 'OPENIMAGEDENOISE'
scene.render.resolution_x=2560;scene.render.resolution_y=1440
bpy.ops.file.pack_all()
if 'save' in args:
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'blender/ASTERIA_ODY01.blend'),compress=True)
print('BUILT',len(bpy.data.objects),'objects',len(bpy.data.meshes),'meshes',flush=True)
scene.cycles.samples=12
scene.render.resolution_x=1024;scene.render.resolution_y=576
for name,f in [('Bay',49),('Dawn',94),('Portrait',49),('Hero',96),('Hangar',151),('Check',149)]:
    if 'all' in args or name in args:
        scene.frame_set(f);scene.camera=cams[name]
        scene.render.filepath=str(ROOT/f'work/{name}_test.png')
        bpy.ops.render.render(write_still=True)
