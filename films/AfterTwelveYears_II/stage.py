from pathlib import Path
import sys,time,os,subprocess,bpy
F=Path(__file__).resolve().parent;sys.path[:0]=[str(F),str(F.parents[1]/'training/p114/stage')]
from layout import *
from grade import camera_options
import fixture as fx
from hub import architecture
from mathutils import Vector as V, Quaternion as Q
from bpy_extras.object_utils import world_to_camera_view
args=sys.argv[sys.argv.index('--')+1:]
preview=args[0]=='test';bake=args[0]=='bake';width=int(args[1]);spp=int(args[2]);dest=F/args[3];dest.mkdir(exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=str(T.parent/'ASTERIA/blender/Solitude.blend'),load_ui=False)
bpy.context.preferences.filepaths.save_version=0
s=bpy.context.scene;s.name='AFTER TWELVE YEARS';s.frame_start=1;s.frame_end=740;s.render.fps_base=1.;s.render.fps=25
camera_options(s,width,spp);s.cycles.volume_max_steps=20;s.view_settings.exposure=-.72
camera=s.camera;camera.rotation_mode='QUATERNION';camdata=camera.data
camdata.sensor_fit='HORIZONTAL';camdata.sensor_width=36.;camdata.clip_start=.025;camdata.clip_end=550000.;camdata.shift_x=camdata.shift_y=0.
col=next(c for c in bpy.data.collections if c.name.startswith('00 '))
robot=[col.objects[row[1]] for row in fx.META['links']]
stand=np.array(fx.META['stand'])
if not preview:
    plan=read(F/'plan.json');fx.META['power_frame']=plan['power_frame']
    with np.load(F/'rig.npz') as z:poses=z['poses'];on=z['power']
col.name='00   /   G1'
props,glow=fx.build(s);rail=architecture(s)
parts=robot+props
for ob in parts:ob.rotation_mode='QUATERNION'
ripples=[]
if not preview:
    # Small wet-film ridges expand only after measured impacts.
    water=fx.material('Reflected wavefront',(.082,.109,.13),.70,.109)
    for hit in plan['steps']:
        if hit['t']>3.2:continue
        for delay in (0.,.106):
            bpy.ops.mesh.primitive_torus_add(major_radius=1.,minor_radius=.009,major_segments=96,minor_segments=6)
            ob=bpy.context.object;ob.name='Ripple / foot '+str(hit['foot'])
            ob.data.materials.append(water);ripples.append((ob,hit,delay))
def setframe(i):
    for ob,hit,delay in ripples:
        age=i/25.-hit['t']-delay
        radius=.055+.43*max(age,0.)
        ob.location=fx.ORG+V([*hit['xy'],.0005 if 0.<=age<.58 else -.45])
        ob.scale=(radius,radius,max(.005,.085*(1.-age/.58)) if age>=0 else .005)
        if bake:
            ob.keyframe_insert('scale',frame=i+1);ob.keyframe_insert('location',frame=i+1)
    if preview:
        c=cam(i);pose=stand.copy()
        pose[:35,0]+=-6.35+i/80*1.32 if i<80 else -4.3 if i<190 else -1.08 if i<310 else -.305
        pose[:35,1]+=.12
        switch=i>=531 and args[3]!='dark'
    else:c=plan['frames'][i];pose=poses[i];switch=bool(on[i])
    for ob,v in zip(parts,pose):
        ob.location=fx.ORG+V(v[:3]);ob.rotation_quaternion=Q(v[3:])
    camera.location=fx.ORG+V(c['eye']);camera.rotation_quaternion=(V(c['look'])-V(c['eye'])).to_track_quat('-Z','Y')
    camdata.lens=c['lens']
    glow(i,switch,bake)
    for j,(socket,light) in enumerate(rail):
        t=max(0.,min(1.,((i-fx.META['power_frame'])/25-.52-.29*j)/.24)) if switch else 0.
        value=t*t*(3-2*t)
        socket.default_value=10.*value;light.energy=118.*value
        if bake:socket.keyframe_insert('default_value',frame=i+1);light.keyframe_insert('energy',frame=i+1)
    if bake:
        for o in parts+[camera]:
            for k in ('location','rotation_quaternion'):o.keyframe_insert(k,frame=i+1)
        camdata.keyframe_insert('lens',frame=i+1)
    bpy.context.view_layer.update()
    if not preview and plan['wipe'][0]<=i<=plan['wipe'][-1]:
        save(dest/f'{i:04}.json',dict(points=[list(world_to_camera_view(s,camera,o.location)) for o in parts],matrix=[list(x) for x in camera.matrix_world]))
if bake:ids=range(740)
elif args[4]=='all':ids=list(range(310,630))+list(range(0,310))+list(range(630,740))
else:ids=[int(x) for x in args[4].split(',')]
for i in ids:
    path=dest/f'{i:04}.png'
    if not bake and not preview and (path.exists() ):continue
    t=time.perf_counter()
    setframe(i)
    if bake:continue
    if not preview and args[4]=='all':s.cycles.samples=spp if 307<=i<585 else 4
    tmp=path.with_suffix('.part.png');s.render.filepath=str(tmp)
    bpy.ops.render.render(write_still=True);os.replace(tmp,path)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader']).decode().strip() if preview or i%30==0 else ''
    print('FINISHED',i,round(time.perf_counter()-t,3),gpu,flush=True)
if bake:
    for ac in bpy.data.actions:
        for f in ac.fcurves:
            for key in f.keyframe_points:key.interpolation='CONSTANT'
    s.frame_set(1);s.render.filepath='//renders/'
    for i,n in [(0,'Footfall'),(80,'Caldera'),(190,'Transit'),(310,'Hatch'),(377,'Palm'),(431,'Switch'),(plan['power_frame'],'Restore'),(545,'Voltmeter'),(585,'Concourse'),(630,'After Twelve Years')]:s.timeline_markers.new(n,frame=i+1)
    s['Source']=plan['credit'];s['Power frame (zero-based)']=plan['power_frame']
    bpy.ops.wm.save_as_mainfile(filepath=str(F/'AfterTwelveYears.blend'),compress=True)
