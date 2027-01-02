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
s=bpy.context.scene;s.name='ASTERIA / P1.11';s.render.fps=50;s.render.fps_base=1.
s.render.resolution_x=1920;s.render.resolution_y=864;s.render.resolution_percentage=100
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
board=mat('Stage',(.032,.042,.083),.18);seam=mat('Grid',(.095,.127,.193),.17)
lighttext=mat('Ivory',(.81,.87,.91),emit=1.27);teal=mat('Teal',(.216,.849,.961),emit=1.382)
danger=mat('Terminal',(.996,.143,.079),emit=1.56);orange=mat('Push',(1,.5,.118),emit=1.64)
def cub(pos,dim,m):
    bpy.ops.mesh.primitive_cube_add(size=1,location=pos);ob=bpy.context.object;ob.dimensions=dim;ob.data.materials.append(m);return ob
cub((0,0,-.030),(18,18,.06),board)
for j in range(-10,11):cub((j*.3,0,.0001),(.0022,6,.0002),seam)
for j in range(-10,11):cub((0,j*.3,.00014),(7,.0024,.00024),seam)
for x in [-1.,1.]:cub((x,0,.00039),(.007,4,.00024),seam)
def link(n,data,collection=None):
    ob=bpy.data.objects.new(n,data);(collection or s.collection).objects.link(ob);return ob
ca=bpy.data.cameras.new('Aligned');cam=link('Aligned',ca)
ca.type='ORTHO';ca.ortho_scale=6.2;cam.location=(0,-7,2.65)
cam.rotation_euler=(V((0,0,.67))-cam.location).to_track_quat('-Z','Y').to_euler();s.camera=cam
for i,pos in enumerate([(-3,-4,6),(3,1,5),(3,-2,3)]):
    lamp=bpy.data.lights.new('Softbox','AREA');lamp.energy=[985,1271,220][i];lamp.color=[(1,.85,.724),(.49,.74,1.),(.80,.67,1)][i];lamp.size=4.38
    ob=link('Light',lamp);ob.location=pos;ob.rotation_euler=(-V(pos)).to_track_quat('-Z','Y').to_euler()

violet=mat('Iris',(.62,.42,1.),emit=1.3)
font_path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/msyhbd.ttc'
cn=None
if font_path.is_file():
    try:cn=bpy.data.fonts.load(str(font_path))
    except RuntimeError:pass

def caption(text,x,z,size,m):
    cr=bpy.data.curves.new(text,'FONT');cr.body=text;cr.size=size;cr.align_x='CENTER';cr.align_y='CENTER'
    if cn and not text.isascii():
        # Convert only the rendered label outlines. No font files or source paths
        # are required on the machine opening the saved project.
        cr.font=cn
        temp=link('typeset',cr)
        dg=bpy.context.evaluated_depsgraph_get()
        data=bpy.data.meshes.new_from_object(temp.evaluated_get(dg))
        bpy.data.objects.remove(temp,do_unlink=True)
        bpy.data.curves.remove(cr)
        if len(data.vertices)==0:raise RuntimeError('Missing caption glyphs')
    else:data=cr
    o=link(text,data);o.data.materials.append(m);o.parent=cam;o.location=(x,z,-2);o.visible_shadow=False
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

columns=[-2.02,0.,2.02]
timeline=[[],[],[]]
anchors=[link(n+' / lane offset',None) for n in ('P1.9','P1.10','P1.11')]
start=1
for j in range(0,len(table),3):
    pair=table[j:j+3]
    head=pair[0]
    n=head['n']
    end=start+n-1
    repeat=head['repeat']
    clip_start=head['first']
    clip_end=head['final']
    title=head['title'] if cn else head['event']
    if head['slow']:title+='    /    0.5x'
    visible(caption(title,0,1.144,.147 if cn else .117,lighttext),start,end)
    s.timeline_markers.new('%02d - %s'%(1+j//3,head['title']),frame=start)
    for index,(a,b,name) in enumerate(head['phases']):
        s.timeline_markers.new(name,frame=start+a)
        msg=name if cn else 'CUE   %02d'%(index+1)
        visible(caption(msg,0,.934,.119,teal),start+a,start+b)
    for k,(at,until,vel,rate) in enumerate(head['segments']):
        if clip_start<=at<=clip_end:
            s.timeline_markers.new('cmd %.2f m/s, %.2f rad/s'%(vel,rate),frame=start+(at-clip_start)*repeat)
    for at,amp,ang in head['events']:
        if at>clip_end or at+5<clip_start:continue
        a=start+max(0,(at+1-clip_start)*repeat)
        b=min(end,start+(at+6-clip_start)*repeat-1)
        visible(caption('PUSH  '+str(round(amp,1))+' Ns',0,.76,.08,orange),a,b)
        s.timeline_markers.new('push',frame=a)
    for lane,t in enumerate(pair):
        anchor=anchors[lane]
        ax,ay=t['shift']
        theta=t['display_yaw'];c=math.cos(theta);ss=math.sin(theta)
        anchor.location=(columns[lane]+ax*c-ay*ss,ax*ss+ay*c,0.)
        anchor.rotation_euler=(0.,0.,theta)
        for prop in ('location','rotation_euler'):
            anchor.keyframe_insert(data_path=prop,frame=start)
        def mark(pos,dim,m):
            o=cub(pos,dim,m);o.parent=anchor
            visible(o,start,end)
        tx,ty,_=t['reference']
        tz=max([0.]+[z for tag,x0,x1,y0,y1,z0,z in t['obstacles']
                     if x0<=tx<=x1 and y0<=ty<=y1 and not tag.startswith('wall')])
        mark((tx,ty,tz+.001),(.10,.005,.002),orange)
        mark((tx,ty,tz+.001),(.005,.10,.002),orange)
        for tag,x0,x1,y0,y1,z0,z1 in t['obstacles']:
            if tag=='floor':continue
            x1=min(x1,1.43-ax)
            if x1<=x0:continue
            if tag.startswith('wall'):
                for z in (.008,z1):
                    mark(((x0+x1)/2,(y0+y1)/2,z),(x1-x0,.014,.007),teal)
            elif z1>0:
                mark(((x0+x1)/2,(y0+y1)/2,z1/2),(x1-x0,y1-y0,z1),seam)
                mark((x0+.003,(y0+y1)/2,z1+.0008),(.006,y1-y0,.0016),orange)
        if lane==2 and t['step'] is not None:
            point=t['step']
            for x,y,m in [(*point['actual'],teal),(*point['unforced'],violet)]:
                for dx,dy in ((0.,.022),(0.,-.022),(.030,0.),(-.030,0.)):
                    o=cub((x,y,.003),(.065 if dy else .005,.005 if dy else .045,.0019),m)
                    o.location.x+=dx;o.location.y+=dy;o.parent=anchor
                    visible(o,start+point['frame'],min(end,start+point['frame']+62))
            s.timeline_markers.new('P1.11 contact / cyan vs unforced violet',frame=start+point['frame'])
        a=t['offset']
        timeline[lane].append(poses[a:a+n])
        visible(caption(t['label'],columns[lane],-1.095,.109,[violet,lighttext,teal][lane]),start,end)
        if t['fall']:
            visible(caption('FALL    /    LAST FRAME',columns[lane],.855,.075,danger),start+t['observed_until'],end)
        elif t['finished'] and t['observed_until']<n-4:
            state=t['result'] if cn else ('PASS' if t['passed'] else 'INCOMPLETE')
            if state:visible(caption(state,columns[lane],.884,.097,teal if t['passed'] else orange),start+t['observed_until'],end)
        t['frame_start']=start
        t['last_measured_frame']=start+t['observed_until']
        t['frame_end']=end
    start=end+1
if cn and cn.users==0:bpy.data.fonts.remove(cn)
for anchor in anchors:
    for f in anchor.animation_data.action.fcurves:
        for point in f.keyframe_points:point.interpolation='CONSTANT'
s.frame_start=1;s.frame_end=start-1
for lane,name in enumerate(('P1.9','P1.10','P1.11')):
    col=bpy.data.collections.new(name);s.collection.children.link(col)
    motion=np.concatenate(timeline[lane],axis=0)
    for j,mesh in enumerate(meshes):
        o=link(name+' / '+mesh.name,mesh,col);o.rotation_mode='QUATERNION';o.parent=anchors[lane]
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
bpy.data.texts.new('Sources / 50Hz').write(json.dumps(table,indent=2,ensure_ascii=False))
bpy.data.texts.new('Unitree / LICENSE').write((ASSET/'LICENSE').read_text())
bpy.context.preferences.filepaths.save_version=0
# Compare sampled Blender transforms to MuJoCo. Column separation is visual only.
maxerr=0.
for record in table:
    lane=record['lane']
    for j in sorted({0,record['n']//2,record['observed_until'],record['n']-1}):
        s.frame_set(record['frame_start']+j)
        for i,o in enumerate(s.collection.children[lane].objects):
            v=poses[record['offset']+j,i].copy()
            err=np.max(np.abs(np.r_[o.location[:],o.rotation_quaternion[:]]-v))
            # Also compare world positions after the fixed per-chapter display offset.
            x,y=v[:2]+record['shift']
            angle=record['display_yaw'];c=math.cos(angle);ss=math.sin(angle)
            xyz=[columns[lane]+x*c-y*ss,x*ss+y*c,v[2]]
            err=max(err,np.max(np.abs(np.array(o.matrix_world.translation)-xyz)))
            if err>1.e-5:raise RuntimeError((s.frame_current,record['policy'],i,o.name,list(o.location),v.tolist()))
            maxerr=max(maxerr,err)
assert maxerr<1.e-5,maxerr
s.frame_set(1+table[0]['still']);s.render.filepath='//frames/paired'
bpy.ops.wm.save_as_mainfile(filepath=str(FOLDER/'G1_P111.blend'),compress=True)
(FOLDER/'bake_check.json').write_text(json.dumps({'maxerror':float(maxerr),'nframes':s.frame_end,'table':table},indent=2,ensure_ascii=False),encoding='utf8')
s.frame_set(1+table[0]['still']);s.render.filepath=str(FOLDER/'G1_P111.png')
bpy.ops.render.render(write_still=True)
print('Baked and verified',maxerr,s.frame_end,flush=True)
