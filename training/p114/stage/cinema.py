"""Reproducible Blender film frames. One simulated pose per exact output index.
Blender -b ... -P stage/cinema.py -- --frames 75,121,275 --draft
or --production --first 75 --last 649, or --bake for local Blender projects.
"""
import sys,os,math,json,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from grade import *
from mathutils import Vector,Matrix,Quaternion
import numpy as np
from bpy_extras.object_utils import world_to_camera_view

def command():
    parser=argparse.ArgumentParser()
    parser.add_argument('--first',type=int,default=75)
    parser.add_argument('--last',type=int,default=649)
    parser.add_argument('--frames',type=str)
    parser.add_argument('--spp',type=int,default=0)
    parser.add_argument('--draft',action='store_true')
    parser.add_argument('--production',action='store_true')
    parser.add_argument('--bake',action='store_true')
    parser.add_argument('--static',action='store_true')
    parser.add_argument('--replace',action='store_true')
    return parser.parse_args(sys.argv[sys.argv.index('--')+1:])
def loc(o,r):
    return Vector(o['origin'])+Matrix.Rotation(o['yaw'],3,'Z')@Vector(r)
def pose(s,rig,o,save=False):
    cam=s.camera;i=o['f']
    eye=loc(o,o['eye']);look=loc(o,o['look'])
    cam.location=eye
    cam.rotation_mode='QUATERNION'
    cam.rotation_quaternion=(look-eye).to_track_quat('-Z','Y')
    cam.data.type='PERSP';cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL'
    cam.data.shift_x=cam.data.shift_y=0.
    cam.data.lens=(36.*804./1920.)/(2*math.tan(math.radians(o['vfov']*.5)))
    cam.data.clip_start=.035 if i<475 else .13
    cam.data.clip_end=500000.
    cam.data.dof.use_dof=i<275
    cam.data.dof.aperture_fstop=6.5 if i<175 else 4.8
    cam.data.dof.focus_distance=(look-eye).length
    if rig:rig.set(i,o['origin'],o['yaw'])
    if save:
        for ob in rig.objects+[cam]:
            ob.keyframe_insert('location',frame=i+1)
            ob.keyframe_insert('rotation_quaternion',frame=i+1)
        cam.data.keyframe_insert('lens',frame=i+1)
        cam.data.dof.keyframe_insert('use_dof',frame=i+1)
        cam.data.dof.keyframe_insert('aperture_fstop',frame=i+1)
        cam.data.dof.keyframe_insert('focus_distance',frame=i+1)
    bpy.context.view_layer.update()

def open_set(name,args):
    bpy.ops.wm.open_mainfile(filepath=str(P/(name+'.blend')))
    from rig_dress import dress
    dress(name)
    s=bpy.context.scene
    s.name='ASTERIA / Last shift / '+name
    if not args.static:
        import standin as rig114
        rig=rig114.build()
    else:rig=None
    camera_options(s,960 if args.draft else 1920,args.spp or (4 if args.draft else (10 if name=='Solitude' else 8)))
    s.render.fps_base=1.
    s.frame_start=76 if name=='Receiver' else 476
    s.frame_end=475 if name=='Receiver' else 650
    if name=='Solitude':
        s.view_settings.exposure-=.25
    s.camera.data.dof.use_dof=False
    return s,rig

def project(s,objlist):
    return [list(world_to_camera_view(s,s.camera,ob.location)) for ob in objlist]

def main():
    args=command()
    indices=([int(i) for i in args.frames.split(',')] if args.frames else list(range(args.first,args.last+1)))
    if args.production:indices=[i for i in indices if not 320<=i<410]
    folder=BASE/'shot'/('frames' if args.production else 'preview')
    folder.mkdir(exist_ok=True,parents=True)
    data=json.loads((BASE/'shot/camera.json').read_text())['frames']
    last=None;start=time.perf_counter()
    for name in ('Receiver','Solitude'):
        items=[i for i in indices if data[i]['scene']==name and (args.bake or not args.production or args.replace or not (folder/f'{i:04d}.png').exists())]
        if not items:continue
        s,rig=open_set(name,args)
        for ix,i in enumerate(items):
            o=data[i]
            pose(s,rig,o,args.bake)
            if args.bake:continue
            if rig and not args.production:
                (folder/f'{i:04d}.json').write_text(json.dumps(project(s,rig.objects)))
            dest=folder/f'{i:04d}.png'
            tmp=dest.with_suffix('.part.png')
            s.render.filepath=str(tmp)
            bpy.ops.render.render(write_still=True)
            os.replace(tmp,dest)
            if ix%10==0 or ix+1==len(items) or not args.production:
                print('render',name,i,ix+1,len(items),round(time.perf_counter()-start,2),flush=True)
        if args.bake:
            s['Source']='P1.13 replay at 50 Hz, taking even ticks. Display frames run from one. Display transform only.'
            for a in bpy.data.actions:
                for fc in a.fcurves:
                    for k in fc.keyframe_points:k.interpolation='CONSTANT'
            s.frame_set(items[0]+1)
            for k,n in [(75,'The receiver'),(175,'Inspection'),(275,'Momentum'),(300,'Reveal simulation'),(410,'Return to set'),(475,'The last train')]:
                if k in items:s.timeline_markers.new(n,frame=k+1)
            s.render.filepath='//replay/'
            bpy.context.preferences.filepaths.save_version=0
            dest=BASE/'shot'/('LastShift_'+name+'.blend')
            bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True)
            print('saved',dest,len(items),flush=True)
if __name__=='__main__':main()
