"""Blender 4.5. Replays station G1 meshes at 50 Hz, one frame per control sample."""
from pathlib import Path
import bpy, os, math, json, sys, numpy as np
from mathutils import Vector as V
HERE=Path(__file__).resolve().parent
FOLDER=Path(sys.argv[sys.argv.index('--')+1]).resolve() if '--' in sys.argv else HERE/'run/eval'
ASSET=HERE.parent.parent/'ASTERIA/assets/unitree_g1'
with np.load(FOLDER/'poses.npz',allow_pickle=False) as archive:
    poses=archive['pose'];norms=archive['momentum'];table=json.loads(str(archive['table']));links=json.loads(str(archive['links']))
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene;s.name='ASTERIA / P1.12';s.render.fps=50;s.render.fps_base=1.
s.render.resolution_x=1920;s.render.resolution_y=864;s.render.resolution_percentage=100
s.render.engine='CYCLES';s.cycles.samples=9;s.cycles.max_bounces=2;s.cycles.use_denoising=True
s.world=bpy.data.worlds.new('Studio');s.world.color=(.104,.128,.186)
s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast'
def mat(n,c,metal=0,emit=0):
    m=bpy.data.materials.new(n);m.diffuse_color=(*c,1.);m.use_nodes=True
    p=m.node_tree.nodes['Principled BSDF'];p.inputs['Base Color'].default_value=(*c,1)
    p.inputs['Metallic'].default_value=metal;p.inputs['Roughness'].default_value=.327
    p.inputs['Emission Color'].default_value=(*c,1);p.inputs['Emission Strength'].default_value=emit
    return m
metal=mat('G1 / alloy',(.537,.584,.621),.44);black=mat('G1 / faceplate',(.024,.028,.039),.42)
board=mat('Stage',(.019,.031,.063),.18);seam=mat('Grid',(.061,.095,.140),.17)
lighttext=mat('Ivory',(.81,.87,.91),emit=1.27);teal=mat('Teal',(.216,.849,.961),emit=1.382)
danger=mat('Terminal',(.996,.143,.079),emit=1.56);orange=mat('Push',(1,.5,.118),emit=1.64)
def cub(pos,dim,m):
    bpy.ops.mesh.primitive_cube_add(size=1,location=pos);ob=bpy.context.object;ob.dimensions=dim;ob.data.materials.append(m);return ob
def link(n,data,collection=None):
    ob=bpy.data.objects.new(n,data);(collection or s.collection).objects.link(ob);return ob
ca=bpy.data.cameras.new('Aligned');cam=link('Aligned',ca)
ca.type='ORTHO';ca.ortho_scale=6.2;cam.location=(0,-7,2.15)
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
# Lane-local boards are regenerated per episode. Their XY support comes from the
# inverse of exactly the same rigid transform used by the robot and its target.
edge=mat('Course / cut stone',(.22,.30,.45),.25)
surface=mat('Course / basalt',(.083,.111,.196),.28)
sliver=mat('Course / fine line',(.096,.14,.22),.12)
dark=mat('Backdrop',(.015,.026,.055),.12)
cub((0,0,-1.60),(30,40,.10),dark)
floors=[]
def rect(x0,y0,x1,y1):
    return [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
def clipbox(vertices,bounds):
    for axis,limit,sense in bounds:
        if not vertices:return []
        result=[];v=vertices[-1];prev=(v[axis]-limit)*sense
        for w in vertices:
            now=(w[axis]-limit)*sense
            if (prev<0)!=(now<0):
                a=prev/(prev-now)
                result.append((v[0]+(w[0]-v[0])*a,v[1]+(w[1]-v[1])*a))
            if now>=0:result.append(w)
            prev=now;v=w
        vertices=result
    return vertices

def deck(t,lane,start,end):
    theta=t['display_yaw'];c=math.cos(theta);sn=math.sin(theta)
    ax,ay=t['shift']
    col=columns[lane]
    tilt=math.tan(math.radians(t['slope']))
    lo=-1.13 if lane==0 else -1.006;hi=1.13 if lane==2 else 1.006
    sides=((0,lo,1),(0,hi,-1),(1,-6,1),(1,12,-1))
    def local(x,y):return c*(x+ax)-sn*(y+ay),sn*(x+ax)+c*(y+ay)
    def floor_z(x,y):return (c*x+sn*y-ax)*tilt
    # Combine the grid into a single visible mesh per material and lane, so
    # switching the chapter never leaves old raised geometry in front of a fall.
    groups={}
    def polygon(polygon,height,color,under=None):
        xy=clipbox(polygon,sides)
        if len(xy)<3:return
        points,faces=groups.setdefault(color.name,([],[]))
        off=len(points);n=len(xy)
        points.extend([(col+x,y,floor_z(x,y)+height) for x,y in xy])
        faces.append([off+j for j in range(n)])
        if under is not None:
            points.extend([(col+x,y,floor_z(x,y)+under) for x,y in xy])
            faces.append([off+n+j for j in reversed(range(n))])
            for j in range(n):
                i=off+j;k=off+(j+1)%n
                faces.append([i,i+n,k+n,k])
    def localplate(x0,y0,x1,y1,height,color,under=None):
        polygon([local(x,y) for x,y in rect(x0,y0,x1,y1)],height,color,under)
    polygon(rect(lo,-6,hi,12),0.,board,-.19)
    for j in range(-3,4):
        x=j*.30
        polygon(rect(x-.001,-5,x+.001,5),.00015,sliver)
    for j in range(-16,17):
        y=j*.30
        polygon(rect(lo,y-.001,hi,y+.001),.00017,sliver)
    for x in (-1.,1.):
        polygon(rect(x-.003,-4,x+.003,6),.00021,seam)
    tx,ty,_=t['reference'];tz=0.
    for tag,x0,x1,y0,y1,z0,z1 in t['obstacles']:
        if tag=='floor':continue
        if x0<=tx<=x1 and y0<=ty<=y1:tz=max(tz,z1)
        localplate(x0,y0,x1,y1,z1,surface,z0)
        localplate(x0,y0,x0+.0045,y1,z1+.00025,orange)
        localplate(x0,y0,x1,y0+.003,z1+.00023,edge)
        localplate(x0,y1-.003,x1,y1,z1+.00023,edge)
    localplate(tx-.052,ty-.002,tx+.052,ty+.002,tz+.00045,orange)
    localplate(tx-.002,ty-.052,tx+.002,ty+.052,tz+.00048,orange)
    for paint_name,(vertices,faces) in groups.items():
        paint=bpy.data.materials[paint_name]
        name=f"{t['seed']}   /   {t['policy']}   /   {paint.name}"
        me=bpy.data.meshes.new(name)
        me.from_pydata(vertices,[],faces);me.update()
        o=link(name,me);o.data.materials.append(paint)
        visible(o,start,end)
        if paint==board:floors.append((o,t,0.))
        if paint==surface:floors.append((o,t,1.))
        
# The gauge is a 50 Hz sample-and-hold of measured whole-body |H|. All lanes
# share the same linear range derived from the actual maximum across all clips.
def ribbon(name,x,z,width,height,material):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata([(0,-height/2,0),(width,-height/2,0),(width,height/2,0),(0,height/2,0)],[],[(0,1,2,3)]);mesh.update()
    ob=link(name,mesh);ob.data.materials.append(material);ob.parent=cam
    ob.location=(x,z,-1.998 if material!=seam else -2.001)
    ob.visible_shadow=False
    return ob
def animate_width(ob,series):
    act=bpy.data.actions.new(ob.name);ob.animation_data_create()
    fc=act.fcurves.new('scale',index=0);fc.keyframe_points.add(len(series))
    co=np.column_stack((np.arange(1,len(series)+1),series))
    fc.keyframe_points.foreach_set('co',co.reshape(-1).astype(np.float32))
    fc.keyframe_points.foreach_set('interpolation',np.full(len(series),bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['CONSTANT'].value,dtype=np.int32))
    fc.update();ob.animation_data.action=act
    if hasattr(act,'slots') and len(act.slots):ob.animation_data.action_slot=act.slots[0]

materials={'metal':metal,'black':black}
meshes=[]
for body,tag,stl,paint,offset in links:
    flat=np.fromfile(str(ASSET/'assets'/stl),offset=84,dtype=[('n','3f'),('v','(3,3)f'),('attr','u2')])['v'].reshape(-1,3)
    vertices,faces=np.unique(flat,axis=0,return_inverse=True)
    me=bpy.data.meshes.new(tag);me.from_pydata(vertices.tolist(),[],faces.reshape(-1,3).tolist());me.update()
    me.materials.append(materials[paint]);me.polygons.foreach_set('use_smooth',[True]*len(me.polygons))
    me.set_sharp_from_angle(angle=math.radians(39));meshes.append(me)

columns=[-2.02,0.,2.02]
timeline=[[],[],[]];history=[[],[],[]]
anchors=[link(n+' / lane offset',None) for n in ('P1.10','P1.11','P1.12')]
caption('A S T E R I A      /      G 1',-2.02,1.20,.069,teal)
caption('P1.12      /      50 Hz',-2.02,1.075,.061,lighttext)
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
    visible(caption(title,0,1.171,.134 if cn else .117,lighttext),start,end)
    visible(caption('%02d    /    06      SEED    %d'%(j//3+1,head['seed']),2.02,1.20,.068,lighttext),start,end)
    terrain=('SLOPE    %+.1f deg'%head['slope']) if head['slope'] else head['terrain'].upper()
    visible(caption(terrain,2.02,1.073,.062,teal),start,end)
    s.timeline_markers.new('%02d - %s'%(1+j//3,head['title']),frame=start)
    for index,(a,b,name) in enumerate(head['phases']):
        s.timeline_markers.new(name,frame=start+a)
        msg=name if cn else 'CUE   %02d'%(index+1)
        visible(caption(msg,0,.997,.10,teal),start+a,start+b)
    for k,(at,until,vel,rate) in enumerate(head['segments']):
        if clip_start<=at<=clip_end:
            s.timeline_markers.new('cmd %.2f m/s, %.2f rad/s'%(vel,rate),frame=start+(at-clip_start)*repeat)
    for at,amp,ang in head['events']:
        if at>clip_end or at+5<clip_start:continue
        a=start+max(0,(at+1-clip_start)*repeat)
        b=min(end,start+(at+6-clip_start)*repeat-1)
        visible(caption('PUSH  '+str(round(amp,1))+' Ns',0,.862,.083,orange),a,b)
        s.timeline_markers.new('push',frame=a)
    for lane,t in enumerate(pair):
        anchor=anchors[lane]
        ax,ay=t['shift']
        theta=t['display_yaw'];c=math.cos(theta);ss=math.sin(theta)
        anchor.location=(columns[lane]+ax*c-ay*ss,ax*ss+ay*c,0.)
        anchor.rotation_euler=(0.,0.,theta)
        for prop in ('location','rotation_euler'):
            anchor.keyframe_insert(data_path=prop,frame=start)
        deck(t,lane,start,end)
        a=t['offset']
        timeline[lane].append(poses[a:a+n])
        history[lane].append(norms[a:a+n])
        if t['fall']:
            visible(caption('FALL    /    LAST FRAME',columns[lane],.775,.067,danger),start+t['observed_until'],end)
        elif t['finished'] and t['observed_until']<n-4:
            state=t['result'] if cn else ('PASS' if t['passed'] else 'INCOMPLETE')
            if state:visible(caption(state,columns[lane],.775,.084,teal if t['passed'] else orange),start+t['observed_until'],end)
        t['frame_start']=start
        t['last_measured_frame']=start+t['observed_until']
        t['frame_end']=end
    start=end+1
scale_h=float(max(4,math.ceil(np.max(norms))))
meters=[]
for lane,series in enumerate(history):
    x=columns[lane];color=[violet,lighttext,teal][lane]
    caption(table[lane]['label'],x,-1.02,.094,color)
    ribbon('Momentum scale',x-.67,-1.178,1.34,.017,seam)
    bar=ribbon('Measured momentum / '+str(lane),x-.67,-1.178,1.34,.017,color)
    vals=np.concatenate(series)
    animate_width(bar,vals/scale_h)
    meters.append((bar,vals))
    caption('0',x-.731,-1.178,.055,lighttext)
    caption(str(int(scale_h)),x+.731,-1.178,.055,lighttext)
    caption('ANGULAR MOMENTUM     /     kg m²/s',x,-1.282,.050,lighttext)
if cn:bpy.data.fonts.remove(cn,do_unlink=True)
for anchor in anchors:
    for f in anchor.animation_data.action.fcurves:
        for point in f.keyframe_points:point.interpolation='CONSTANT'
s.frame_start=1;s.frame_end=start-1
for lane,name in enumerate(('P1.10','P1.11','P1.12')):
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
maxerr=0.;board_error=0.;gauge_error=0.
# Check the actual world-space mesh after per-lane rotation and translation.
for board_obj,r,obstacle in floors:
    s.frame_set(r['frame_start'])
    assert not board_obj.hide_render and not board_obj.hide_viewport
    phi=r['display_yaw'];c=math.cos(phi);sn=math.sin(phi)
    ax,ay=r['shift'];k=math.tan(math.radians(r['slope']))
    for face in board_obj.data.polygons:
        if face.normal.z<.9:continue
        for i in face.vertices:
            xy=board_obj.matrix_world@board_obj.data.vertices[i].co
            dx=xy.x-columns[r['lane']];dy=xy.y
            x=c*dx+sn*dy-ax;y=-sn*dx+c*dy-ay
            expected=k*x
            if obstacle:
                heights=[h for name,x0,x1,y0,y1,z0,h in r['obstacles']
                         if name!='floor' and x0-1.e-5<=x<=x1+1.e-5 and y0-1.e-5<=y<=y1+1.e-5]
                assert heights,(r['seed'],x,y)
                expected+=max(heights)
            board_error=max(board_error,abs(xy.z-expected))
assert board_error<1.e-5,board_error
for record in table:
    lane=record['lane']
    for j in sorted({0,record['n']//2,record['observed_until'],record['n']-1}):
        s.frame_set(record['frame_start']+j)
        bar,values=meters[lane]
        gauge_error=max(gauge_error,abs(bar.scale.x*scale_h-values[s.frame_current-1]))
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
assert maxerr<1.e-5 and gauge_error<1.e-5,(maxerr,gauge_error)
s.frame_set(1+table[0]['still']);s.render.filepath='//frames/paired'
bpy.ops.wm.save_as_mainfile(filepath=str(FOLDER/'G1_P112.blend'),compress=True)
(FOLDER/'bake_check.json').write_text(json.dumps({'maxerror':float(maxerr),'ground_error':float(board_error),'gauge_error':float(gauge_error),'gauge_max':scale_h,'nframes':s.frame_end,'table':table},indent=2,ensure_ascii=False),encoding='utf8')
s.frame_set(1+table[0]['still']);s.render.filepath=str(FOLDER/'G1_P112.png')
bpy.ops.render.render(write_still=True)
print('Baked and verified',maxerr,'floor',board_error,'gauge',gauge_error,'frames',s.frame_end,flush=True)
