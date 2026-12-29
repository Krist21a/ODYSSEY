"""Run on the saved .blend with -P, no edits to the source file."""
import bpy,os,sys,json,time
from pathlib import Path
import numpy as np
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
out=ROOT/'media';out.mkdir(exist_ok=True)
s=bpy.context.scene
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
cameras={o.name[:2]:o for o in bpy.data.objects if o.type=='CAMERA'}
print('scene',s.name,'cameras',list(cameras),flush=True)
if 'verify' in args:
    tr=np.load(ROOT/'p1/motion.npz')
    pos=rot=0.
    for frame,tgt in enumerate(tr['body'],1):
        s.frame_set(frame)
        for idx,n in enumerate(tr['names'][1:],1):
            obj=bpy.data.objects[str(n)];p,q,sc=obj.matrix_world.decompose()
            diff=np.linalg.norm(np.asarray(p)-tgt[idx,:3])
            cos=np.dot(q,tgt[idx,3:])/np.linalg.norm(q)
            pos=max(pos,float(diff));rot=max(rot,float(2*np.arccos(np.clip(abs(cos),0,1))))
    assert pos<1.e-6 and rot<2.e-5,(pos,rot)
    imgs=[im for im in bpy.data.images if im.source=='FILE']
    assert all(im.packed_file for im in imgs) and len(imgs)>=1
    report=dict(version=bpy.app.version_string,frames=len(tr['body']),fps=s.render.fps,
           transforms_checked=30*len(tr['body']),max_position_error_m=pos,max_orientation_error_rad=rot,
           packed_images=[im.name for im in imgs],collections=[c.name for c in bpy.data.collections],
           objects=len(bpy.data.objects),cameras=[x.name for x in cameras.values()])
    (ROOT/'checks/blender.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print('VERIFIED',pos,rot,flush=True)
if set(args)&{'stills','film','short'}:
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type='OPTIX';prefs.refresh_devices()
    for d in prefs.devices:d.use=d.type=='OPTIX'
    s.cycles.device='GPU' if any(d.use for d in prefs.devices) else 'CPU'
    s.cycles.denoiser='OPTIX' if s.cycles.device=='GPU' else 'OPENIMAGEDENOISE'
    s.render.use_persistent_data=True
    # Reuse identical evaluated meshes for the renderer only. Retain the editable originals on disk.
    deps=bpy.context.evaluated_depsgraph_get()
    cache={};pairs=[]
    for o in s.objects:
        if o.type=='MESH' and len(o.modifiers)==1 and o.modifiers[0].type=='WEIGHTED_NORMAL':
            key=o.data.name
            if key not in cache:cache[key]=bpy.data.meshes.new_from_object(o.evaluated_get(deps),depsgraph=deps)
            pairs.append((o,cache[key]))
    for o,me in pairs:
        o.modifiers.clear();o.data=me
    bpy.context.view_layer.update()
    print('preflight',len(cache),len(pairs),s.cycles.device,flush=True)
if 'stills' in args:
    s.render.image_settings.file_format='PNG'
    for cam,name,frame,width,samples in [('06','FirstLight',94,3840,56),('01','Cargo03',150,3840,48),('02','Optics',48,2560,64),('04','Asteria',53,3200,48),('03','Inspection',94,2560,40),('05','Readiness',149,2560,36)]:
        if len([x for x in args if x.isdigit()]) and cam not in args:continue
        s.camera=cameras[cam];s.frame_set(frame)
        s.render.resolution_x=width;s.render.resolution_y=width*9//16
        s.cycles.samples=samples
        s.render.filepath=str(out/(name+'.png'))
        print('EXPOSE',name,flush=True);t0=time.time()
        bpy.ops.render.render(write_still=True)
        print('DONE',name,time.time()-t0,flush=True)
if 'film' in args or 'short' in args:
    # Four contiguous takes, t=(frame-1)/25. The full motion plays once at real time.
    folder=ROOT/'work'/'dailies'
    folder.mkdir(exist_ok=True)
    s.render.resolution_x=1280;s.render.resolution_y=720
    s.cycles.max_bounces=3;s.cycles.diffuse_bounces=1;s.cycles.glossy_bounces=2
    s.cycles.samples=12;s.cycles.use_adaptive_sampling=False
    s.render.image_settings.file_format='PNG';s.render.image_settings.compression=10
    s.render.filepath=str(folder/'ody_')
    s.render.use_overwrite=False
    takes=[(1,54,'04',1.01,.90),(55,102,'02',1.105,1.03),(103,172,'03',1.005,1.110),(173,250,'01',.99,1.085)]
    for a,b,cam,aa,bb in takes:
        c=cameras[cam]
        axis=c.rotation_euler.to_matrix()@Vector((0,0,-1))
        dist=c.data.dof.focus_distance
        look=c.location+axis*dist
        for f,d in [(a,aa),(b,bb)]:
            c.location=look-axis*dist*d
            c.keyframe_insert(data_path='location',frame=f)
            c.data.dof.focus_distance=dist*d
            c.data.dof.keyframe_insert(data_path='focus_distance',frame=f)
        mark=s.timeline_markers.new('Take '+cam,frame=a);mark.camera=c
    s.frame_start=1;s.frame_end=6 if 'short' in args else 250
    s.camera=cameras['04'];s.frame_set(1)
    def completed(sc):
        if sc.frame_current%10==0 or sc.frame_current<8:print('EXPOSED',sc.frame_current,round(time.time()-start,1),flush=True)
    start=time.time();bpy.app.handlers.render_write.append(completed)
    bpy.ops.render.render(animation=True)
    print('Finished dailies',round(time.time()-start,1),flush=True)
