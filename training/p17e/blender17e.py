"""Blender 4.5. Replays station G1 meshes at 50 Hz, one frame per control sample."""
from pathlib import Path
import bpy, os, math, json, sys, numpy as np
from mathutils import Vector as V
HERE=Path(__file__).resolve().parent
FOLDER=Path(sys.argv[sys.argv.index('--')+1]).resolve() if '--' in sys.argv else HERE/'run/eval'
ASSET=HERE.parent.parent/'ASTERIA/assets/unitree_g1'
with np.load(FOLDER/'poses.npz',allow_pickle=False) as archive:
    poses=archive['pose'];table=json.loads(str(archive['table']));links=json.loads(str(archive['links']))
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene;s.name='ASTERIA / P1.7E';s.render.fps=50;s.render.fps_base=1.
s.render.resolution_x=1920;s.render.resolution_y=840;s.render.resolution_percentage=100
s.render.engine='CYCLES';s.cycles.samples=6;s.cycles.max_bounces=2;s.cycles.use_denoising=True
s.world=bpy.data.worlds.new('Studio');s.world.color=(.143,.174,.201)
s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast'
def mat(n,c,metal=0,emit=0):
    m=bpy.data.materials.new(n);m.diffuse_color=(*c,1.);m.use_nodes=True
    p=m.node_tree.nodes['Principled BSDF'];p.inputs['Base Color'].default_value=(*c,1)
    p.inputs['Metallic'].default_value=metal;p.inputs['Roughness'].default_value=.327
    p.inputs['Emission Color'].default_value=(*c,1);p.inputs['Emission Strength'].default_value=emit
    return m
metal=mat('G1 / alloy',(.537,.584,.621),.44);black=mat('G1 / faceplate',(.024,.028,.039),.42)
board=mat('Stage',(.028,.041,.053),.18);seam=mat('Grid',(.094,.139,.174),.17)
lighttext=mat('Ivory',(.81,.87,.91),emit=1.27);teal=mat('Teal',(.216,.849,.961),emit=1.382)
danger=mat('Terminal',(.996,.143,.079),emit=1.56);orange=mat('Push',(1,.5,.118),emit=1.64)
def cub(pos,dim,m):
    bpy.ops.mesh.primitive_cube_add(size=1,location=pos);ob=bpy.context.object;ob.dimensions=dim;ob.data.materials.append(m);return ob
cub((0,0,-.030),(18,18,.06),board)
for j in range(-10,11):cub((j*.3,0,.0001),(.0022,6,.0002),seam)
for j in range(-10,11):cub((0,j*.3,.00014),(7,.0024,.00024),seam)
for x in [0.]:cub((x,0,.00039),(.007,4,.00024),seam)
def link(n,data,collection=None):
    ob=bpy.data.objects.new(n,data);(collection or s.collection).objects.link(ob);return ob
ca=bpy.data.cameras.new('Aligned');cam=link('Aligned',ca)
ca.type='ORTHO';ca.ortho_scale=6.18;cam.location=(0,-7,2.65)
cam.rotation_euler=(V((0,0,.748))-cam.location).to_track_quat('-Z','Y').to_euler();s.camera=cam
for i,pos in enumerate([(-3,-4,6),(3,1,5),(3,-2,3)]):
    lamp=bpy.data.lights.new('Softbox','AREA');lamp.energy=[985,1271,220][i];lamp.color=[(1,.85,.724),(.46,.713,1.),(.77,.89,1)][i];lamp.size=4.38
    ob=link('Light',lamp);ob.location=pos;ob.rotation_euler=(-V(pos)).to_track_quat('-Z','Y').to_euler()
def caption(text,x,z,size,m):
    cr=bpy.data.curves.new(text,'FONT');cr.body=text;cr.size=size;cr.align_x='CENTER';cr.align_y='CENTER'
    o=link(text,cr);o.data.materials.append(m);o.parent=cam;o.location=(x,z,-2);o.visible_shadow=False
    return o
def visible(o,a,b):
    for k,show in [(a-1,False),(a,True),(b,True),(b+1,False)]:
        o.hide_viewport=not show;o.hide_render=not show
        o.keyframe_insert(data_path='hide_viewport',frame=k);o.keyframe_insert(data_path='hide_render',frame=k)
materials={'metal':metal,'black':black}
meshes=[]
for body,tag,stl,paint,offset in links:
    flat=np.fromfile(str(ASSET/'assets'/stl),offset=84,dtype=[('n','3f'),('v','(3,3)f'),('attr','u2')])['v'].reshape(-1,3)
    vertices,faces=np.unique(flat,axis=0,return_inverse=True)
    me=bpy.data.meshes.new(tag);me.from_pydata(vertices.tolist(),[],faces.reshape(-1,3).tolist());me.update()
    me.materials.append(materials[paint]);me.polygons.foreach_set('use_smooth',[True]*len(me.polygons))
    me.set_sharp_from_angle(angle=math.radians(39));meshes.append(me)
columns=[-1.52,1.52];timeline=[[],[]];start=1
for j in range(0,len(table),2):
    trio=table[j:j+2];head=trio[0];n=max(t['n'] for t in trio);end=start+n-1
    visible(caption(head['event']+'      /      '+str(head['seed']),0,1.175,.116,lighttext),start,end)
    s.timeline_markers.new(head['event'],frame=start)
    s.timeline_markers.new('start walking',frame=start+head['cmd_on'])
    s.timeline_markers.new('stop request',frame=start+head['cmd_off'])
    for at,until,vel,rate in head['segments'][1:]:
        s.timeline_markers.new('command %.2f m/s, %.2f rad/s'%(vel,rate),frame=start+at)
    for extra,(at,amp,ang) in enumerate(head['events']):
        visible(caption('PUSH   '+str(round(amp,1))+' Ns',0,.959,.087,orange),start+at+1,start+at+5)
        s.timeline_markers.new('push '+str(extra+1),frame=start+at+1)
    for lane,trace in enumerate(trio):
        tx,ty,_=trace['target'];tx+=columns[lane]+trace['shift']
        tz=max([0.]+[z for tag,x0,x1,y0,y1,z0,z in trace['obstacles'] if x0<trace['target'][0]<x1 and y0<ty<y1])
        for ax in (0,1):
            visible(cub((tx,ty,tz+.001),(.10 if ax else .004,.004 if ax else .10,.002),orange),start,end)
        for tag,x0,x1,y0,y1,z0,z1 in trace['obstacles']:
            if tag=='floor':continue
            # Floor spans two panels. Omit out-of-panel geometry and show the near wall as rails.
            x1=min(x1,1.499-trace['shift'])
            x=columns[lane]+trace['shift']+(x0+x1)/2
            if tag.startswith('wall'):
                for z in (.008,z1):
                    visible(cub((x,(y0+y1)/2,z),(x1-x0,.024,.010),teal),start,end)
                for edge in (x0,x1):
                    visible(cub((columns[lane]+trace['shift']+edge,(y0+y1)/2,z1/2),(.009,.009,z1),teal),start,end)
            else:
                visible(cub((x,(y0+y1)/2,z1/2),(x1-x0,y1-y0,z1),seam),start,end)
                visible(cub((columns[lane]+trace['shift']+x0+.003,(y0+y1)/2,z1+.0008),(.006,y1-y0,.0016),orange),start,end)
        a=trace['offset'];sz=trace['n'];seq=poses[a:a+sz]
        if sz<n:seq=np.concatenate([seq,np.repeat(seq[-1:],n-sz,axis=0)])
        seq=seq.copy();seq[:,:,0]+=trace['shift']
        timeline[lane].append(seq)
        visible(caption(trace['label'],columns[lane],-1.073,.105,teal if lane==1 else lighttext),start,end)
        if trace['reason']=='fall':
            visible(caption('FALL    /    LAST FRAME',columns[lane],.816,.076,danger),start+sz-1,end)
        trace['frame_start']=start;trace['last_measured_frame']=start+sz-1
    start=end+1
s.frame_start=1;s.frame_end=start-1
for lane,name in enumerate(('Comparison A','Comparison B')):
    col=bpy.data.collections.new(name);s.collection.children.link(col)
    motion=np.concatenate(timeline[lane],axis=0)
    motion[:,:,0]+=columns[lane]
    for j,mesh in enumerate(meshes):
        o=link(name+' / '+mesh.name,mesh,col);o.rotation_mode='QUATERNION'
        act=bpy.data.actions.new(o.name);o.animation_data_create()
        for k in range(7):
            fc=act.fcurves.new('location' if k<3 else 'rotation_quaternion',index=k if k<3 else k-3)
            fc.keyframe_points.add(len(motion))
            co=np.column_stack((np.arange(1,len(motion)+1),motion[:,j,k]))
            fc.keyframe_points.foreach_set('co',co.reshape(-1).astype(np.float32))
            fc.keyframe_points.foreach_set('interpolation',np.full(len(motion),bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['CONSTANT'].value,dtype=np.int32))
            fc.update()
        o.animation_data.action=act
        if hasattr(act,'slots') and len(act.slots):o.animation_data.action_slot=act.slots[0]
s.frame_set(1)
for a in bpy.context.screen.areas:
    if a.type=='VIEW_3D':
        sp=a.spaces.active;sp.region_3d.view_perspective='CAMERA';sp.region_3d.view_camera_zoom=7
        sp.shading.color_type='MATERIAL';sp.overlay.show_overlays=False
bpy.data.texts.new('Sources / 50Hz').write(json.dumps(table,indent=2))
bpy.data.texts.new('Unitree / LICENSE').write((ASSET/'LICENSE').read_text())
bpy.context.preferences.filepaths.save_version=0
# Compare sampled Blender transforms to MuJoCo. Column separation is visual only.
maxerr=0.
for record in table:
    lane=record['lane']
    for j in (0,record['n']//2,record['n']-1):
        s.frame_set(record['frame_start']+j)
        for i,o in enumerate(s.collection.children[lane].objects):
            v=poses[record['offset']+j,i].copy();v[0]+=columns[lane]+record['shift']
            err=np.max(np.abs(np.r_[o.location[:],o.rotation_quaternion[:]]-v))
            if err>1.e-5:raise RuntimeError((s.frame_current,record['policy'],i,o.name,list(o.location),v.tolist()))
            maxerr=max(maxerr,err)
assert maxerr<1.e-5,maxerr
s.frame_set(1);s.render.filepath='//frames/paired'
bpy.ops.wm.save_as_mainfile(filepath=str(FOLDER/'G1_P17E.blend'),compress=True)
(FOLDER/'bake_check.json').write_text(json.dumps({'maxerror':float(maxerr),'nframes':s.frame_end,'table':table},indent=2))
s.frame_set(126);s.render.filepath=str(FOLDER/'G1_P17E.png')
bpy.ops.render.render(write_still=True)
print('Baked and verified',maxerr,s.frame_end,flush=True)
