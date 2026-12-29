"""V03. Smooth hard surface shells around the fixed ODY-01 body frames. Modelling units in mm."""
import sys, os, math
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/'blender'))
import ody
import foundry as f
from foundry import *
device()
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
styles={'B':'V03'}
ice=mat('V03 / 01   Porcelain white',(.719,.749,.814),.17,.292,0,coat=.215)
frost=mat('V03 / 02   Pearl grey',(.49,.51,.594),.61,.237,140,coat=.28)
violet=mat('V03 / 03   Ion violet',(.115,.013,.386),.475,.272,0,coat=.335)
iris=mat('V03 / 04   Ultra violet',(.233,.029,.812),.39,.205,197,coat=.42)
plum=mat('V03 / 05   Aubergine',(.061,.010,.175),.62,.249,170,coat=.38)
silk=mat('V03 / 06   Titanium',(.213,.226,.296),.91,.254,164)
basalt=mat('V03 / 07   Black oxide',(.019,.0195,.029),.57,.31,0,coat=.106)
black=mat('V03 / 08   Carbon',(.006,.0068,.012),.29,.366,0)
gloss=mat('V03 / 09   Sapphire',(.003,.004,.008),.52,.142,coat=.23)
soft=mat('V03 / 10   Elastomer',(.007,.0072,.012),.08,.48,250)
barrel=mat('V03 / 11   Optical coating',(.014,.005,.052),.79,.084,coat=.65)
aura=mat('V03 / 12   Excitation',(.238,.003,1.0),.20,.225,light=3.35)
arc=mat('V03 / 13   Arc',(.436,.086,1),.07,.19,light=6.1)
point=mat('V03 / 14   Pin light',(.742,.50,1),.12,.17,light=8)
ink=mat('V03 / 15   White ink',(.766,.778,.87),.08,.35)

mm=lambda p:tuple(a*.001 for a in p)
def disk(n,x,y,z,r,d,m,p,ax='X',b=.3,N=52):
    return cyl(n,mm((x,y,z)),r*.001,d*.001,m,ax,b*.001,p,N)
def box(n,xyz,w,m,p,b=.5,rot=None):
    return block(n,mm(xyz),mm(w),m,b*.001,rot,p)


def smooth_part(n,ring,m,p,segments=56,rot=None,depth=2):
    # Closed B-spline surface. Each row gives height, X centre, X & Y radii.
    v=[];faces=[]
    for row in ring:
        z,x,rx,ry=row[:4]
        e=row[4] if len(row)>4 else .82
        sy=row[5] if len(row)>5 else 0
        rise=row[6] if len(row)>6 else 0
        lean=row[7] if len(row)>7 else 0
        for k in range(segments):
            a=2*pi*(k+.5)/segments
            c=math.copysign(abs(cos(a))**e,cos(a));s=math.copysign(abs(sin(a))**e,sin(a))
            v.append(mm((x+rx*c,sy+ry*s,z+rise*s*s+lean*c)))
    for j in range(len(ring)-1):
        for k in range(segments):
            a=j*segments+k;b=j*segments+(k+1)%segments
            faces.append((a,b,b+segments,a+segments))
    faces.extend([tuple(reversed(range(segments))),tuple(range(len(v)-segments,len(v)))])
    obj=mesh(n,v,faces,m,par=p,rot=rot,smooth=True)
    sub=obj.modifiers.new('Mould finish','SUBSURF');sub.levels=1;sub.render_levels=depth
    return obj

def skin(n,fn,m,p,nx=100,ny=30,depth=1.,edge=.42):
    v=[];faces=[]
    for k in range(ny+1):
        for j in range(nx+1):
            v.append(mm(fn(2*j/nx-1,k/ny)))
    for k in range(ny):
        for j in range(nx):
            a=k*(nx+1)+j
            faces.append((a,a+1,a+nx+2,a+nx+1))
    obj=mesh(n,v,faces,m,par=p,smooth=True)
    sol=obj.modifiers.new('Sunk edge','SOLIDIFY');sol.thickness=depth*.001;sol.offset=-1
    if edge:
        he=obj.modifiers.new('Soft perimeter','BEVEL');he.width=edge*.001;he.segments=3;he.limit_method='ANGLE';he.angle_limit=.55;he.harden_normals=True
    return obj

def head(t):
    collection('03   /   Optical enclosure')
    h=empty('Cranial unit',(0,0,.421),None,t)
    # The internal helmet profile controls both the shell and the conformal visor.
    # Nominal crown +118, chin -96, maximum shell width 164 mm.
    rows=[(-96,37,13,14),(-93,34,30,33),(-87,28,46,44),(-77,21,61,51),
          (-58,13,75,60),(-34,6,88,70),(-8,2,95,78),(17,-1,98,81),
          (42,-4,96,82),(61,-6,91,79),(78,-8,82,72),(93,-10,69,61),
          (105,-12,52,47),(113,-13,34,31),(117,-13,16,15),(118,-13,3,3)]
    def cat(z):
        i=next(k for k in range(len(rows)-1) if rows[k+1][0]>=z)
        a,b,c,d=rows[max(i-1,0)],rows[i],rows[i+1],rows[min(i+2,len(rows)-1)]
        dt=c[0]-b[0];v=(z-b[0])/dt;w=1-v
        return [b[k]*w*w*(1+2*v)+c[k]*v*v*(3-2*v)+dt*(w*w*v*(c[k]-a[k])/(c[0]-a[0])-v*v*w*(d[k]-b[k])/(d[0]-b[0])) for k in (1,2,3)]
    def surface(z,a,off):
        cx,rx,ry=cat(z);c=cos(a);s=sin(a)
        return (cx+(rx+off)*c*(1+.123*s*s),(ry+off)*s*(1+.102*c*c),z)
    steps=[r[0]+(rows[i+1][0]-r[0])*j/6 for i,r in enumerate(rows[:-1]) for j in range(6)]+[118]
    v=[mm(surface(z,2*pi*l/108,0)) for z in steps for l in range(108)]
    faces=[]
    for k in range(len(steps)-1):
        for j in range(108):
            a=k*108+j;b=k*108+(j+1)%108;faces.append((a,b,b+108,a+108))
    faces.extend([tuple(reversed(range(108))),tuple(range(len(v)-108,len(v)))])
    o=mesh('Ceramic / uninterrupted crown',v,faces,ice,par=h,smooth=True)
    o['nominal_height_mm']=214;o['width_without_sensor_caps_mm']=164
    def screen(u,v,offset,margin):
        a=u*(1.208-.014*margin)*(.997-.035*(2*v-1)**6-.041*(1-v)**3)
        # Evaluate the border at true azimuth to keep a positive Jacobian at the corners.
        t=a/1.208
        # No eyes or separate facial pieces. The top and bottom edges return around the temples.
        high=57.2-19*t*t-6*t**8-1.12*margin
        low=-85+44*t*t+20*t**6+1.46*margin
        return surface(low+(high-low)*v,a,offset)
    for key,m,off,margin,depth in [('Visor / floating gasket',soft,1.32,0,2.4),('Visor / titanium lip',silk,1.87,1.86,1.18),('Visor / optical glass',gloss,2.76,2.72,1.72)]:
        skin(key,lambda u,v:screen(u,v,off,margin),m,h,180,86,depth,.42)
    # One quiet optical horizon, level at the front, with tapered ends.
    def slot(width,half,off):
        def pt(u,v):
            z=5.7+1.55*u*u+half*(2*v-1)*(.99-.73*u**8)
            return surface(z,(width-.01*(2*v-1)**4)*u,off)
        return pt
    skin('Optical horizon / bed',slot(.895,3.05,3.07),black,h,96,9,1.15,.16)
    skin('Optical horizon / filter',slot(.848,1.49,3.44),aura,h,96,8,.56,.11)
    skin('Optical horizon / core',slot(.805,.61,3.62),arc,h,96,6,.4,.07)
    for s in (-1,1):
        for y,r,d,m in [(78,28,12,basalt),(83.5,26.9,4.55,violet),(86.1,23.7,1.6,silk),(86.8,22.5,1.38,black),(87.35,20.8,1.6,basalt)]:
            disk('Temple / flush coupling',-9,s*y,12,r,d,m,h,'Y',.57,80)
        # Inset arc at the rear of the temple pad, without labels or symbols.
        hose('Temple / violet edge',[mm((-9+24.78*cos(a),86.1*s,12+24.78*sin(a))) for a in np.linspace(2.43,3.87,15)],.00051,aura,h)
    smooth_part('Throat / sleeve',[(296,0,47,48),(298,0,49,49),(307,0,48,48),(325,0,47,47),(355,1,48,48),(384,6,43,45),(399,9,37,41)],soft,t)
    for z,r,d,m in [(303,55,11,basalt),(310,55,2.5,silk),(315,54,6.5,plum),(321,53.8,4,black),(327,53.7,6,basalt),(332,52.8,1.6,silk)]:
        disk('Neck / rotary base',0,0,z,r,d,m,t,'Z',.52,72)
    smooth_part('Occipital base',[(-89,-10,15,25),(-83,-11,46,41),(-61,-13,60,55),(-21,-12,67,63)],basalt,h)
    return h


def torso(b):
    collection('04   /   Torso')
    t=b['torso_link'];pel=b['pelvis']
    smooth_part('Torso / compliant core',[(-28,0,57,60),(20,0,59,63),(46,3,67,69),(106,3,77,85),(173,5,88,101,.71),(252,5,86,105,.72),(279,3,80,94),(306,0,60,66),(309,0,54,60)],black,t)
    smooth_part('Thorax / floating ceramic shell',[
        (138,9,79,82,.75,0,53,-3),(138,10,86,100,.74,0,54,-3),
        (143,10,88,103,.74,0,53,-3),(165,10,91,106,.73,0,45,-2),
        (212,10,95,112,.73,0,24,-1),(245,8,93,113,.74,0,10,0),
        (273,7,87,110,.75),(288,3,78,100,.77),(299,0,66,76,.76),(302,0,61,64),(301,0,51,57)],ice,t)
    smooth_part('Thorax / reveal',[(119,8,78,88,.73,0,50,-3),(121,8,84,98,.74,0,53,-3),
        (124,8,85,99,.73,0,54,-3),(134,9,86,101,.74,0,54,-3),(136,9,85,99,.74,0,54,-3),(140,8,81,94,.74,0,54,-3)],violet,t)
    smooth_part('Abdomen / cover',[(13,1,56,59),(20,2,65,67),(52,4,71,74,.76),(102,5,78,89,.75,0,27),(113,6,84,96,.75,0,54,-3),(119,6,82,96,.75,0,54,-3),(123,6,74,90,.75,0,52)],basalt,t)
    # Two close-fitting lateral composite inserts protect the sides at the waist.
    for sign in [-1,1]:
        for j in range(3):
            hose('Flank / expansion seam',[mm((x,sign*(64+j*3+dy),z+14*j)) for x,dy,z in [(48,-9,55),(32,6,67),(0,15,80),(-32,5,85)]],.00164,black,t)
    for i in range(3):
        disk('Abdominal seal',0,0,7+12*i,66+1.25*i,11.6,soft,pel,'Z',2.8,64)
    smooth_part('Pelvis / graphite shell',[(-144,0,37,48),(-128,2,57,65),(-91,4,70,79,.7),(-52,0,73,81,.68),(-17,0,69,78,.68),(-9,0,64,71)],basalt,pel)
    smooth_part('Pelvis / ridge',[(-66,2,61,71,.73,0,12),(-63,2,72,81,.73,0,12),(-59,2,74,84,.73,0,12),(-36,2,74,83,.73,0,5),(-31,2,72,82,.73,0,5),(-29,1,69,77,.73,0,5)],black,pel)
    # Flat replaceable rear thermal module.
    box('Cooling unit / seal',(-80,0,202),(41,154,168),black,t,19)
    box('Cooling unit / shell',(-99,0,207),(29,143,153),basalt,t,12)
    box('Cooling unit / insert',(-112,0,224),(8,109,69),plum,t,3.6)
    for k in range(6):box('Spine / radiator',(-116.1,0,207+k*7),(2.45,82,2.85),black,t,.99)
    box('Cooling unit / witness',(-113.4,0,158),(1.9,45,1.81),violet,t,.63)

def limbs(b,s):
    def link(name):return b[('right_' if s<0 else 'left_')+name+'_link']
    def hub(p,x,y,z,r,tint=False):
        for mult,off,d,m in [(1,0,9,soft),(.915,4,5,basalt),(.78,6,3,violet if tint else silk),(.703,7.25,2.7,black),(.627,8.6,2.3,basalt)]:
            disk('Actuator / concentric bearing',x,s*(y+off),z,mult*r,d,m,p,'Y',.73,56)
    disk('Shoulder / inner coupler',0,23*s,0,28,60,black,link('shoulder_pitch'),'Y',4.2)
    p=link('shoulder_roll')
    disk('Shoulder / spindle',0,0,-80,37,39,black,p,'Z',3.5)
    smooth_part('Shoulder / polished violet',[(-64,0,39,43,.86,3*s,0,3),(-62,0,48,49,.83,6*s,0,4),
        (-58,0,51,53,.82,7*s,0,4),(-35,0,55,56,.82,7*s,0,2),(-2,-1,56,57,.83,7*s),(19,-3,51,54,.86,8*s),
        (38,-5,36,41,.87,7*s),(45,-6,22,28,.87,5*s),(48,-7,11,13,.94,4*s)],violet,p)
    smooth_part('Shoulder / seal',[(-73,0,40,40,.84,4*s,0,4),(-70,0,48,49,.84,4*s,0,4),(-64,0,49,50,.83,5*s,0,4),(-61,0,42,44,.84,4*s,0,3)],black,p)
    # End caps are recessed and have no serial plates.
    hub(p,0,58,-6,26)
    arm=link('shoulder_yaw')
    smooth_part('Arm / upper housing',[(-81,10,31,32),(-77,10,37,37),(-45,7,39,40),(-13,4,42,43),(10,0,45,43),(18,0,41,41)],basalt,arm)
    fore=link('elbow')
    hub(fore,1,34,0,29,True)
    smooth_part('Forearm / ceramic gauntlet',[(11,6,34,35),(18,7,45,44),(37,7,46,45),(67,7,44,43),(98,5,40,39),(112,3,37,37),(116,3,34,34),(117,3,30,30)],ice,fore,rot=(0,pi/2,0))
    wrist=link('wrist_roll')
    for x,r,d,m in [(15,34,15,black),(27,34.6,11,violet),(36,33,6,basalt)]:
        disk('Wrist / rotary seal',x,0,0,r,d,m,wrist,b=1.23)
    hand=link('wrist_pitch');hub(hand,0,24,0,19)
    disk('Wrist / conduit',47,0,0,31.8,28,basalt,hand,b=3.25)
    box('Hand / dorsal shield',(67,7*s,-31),(51,45,11),basalt,link('wrist_yaw'),4.9,(0,-.08,0))
    hip=link('hip_roll');hub(hip,26,48,-24,39,True)
    smooth_part('Hip / black shield',[(-103,24,37,43),(-96,25,50,47),(-57,28,55,50),(-13,27,55,51),(17,27,49,48),(31,28,37,37)],basalt,hip)
    thigh=link('hip_yaw')
    smooth_part('Thigh / ceramic', [(-170,-65,44,37),(-166,-62,70,48,.71),(-153,-55,80,51,.73),(-127,-45,76,54,.78),(-73,-20,71,55,.79),(-28,-4,67,55,.77),(-15,-1,63,53,.75),(-11,-2,50,47)],ice,thigh)
    smooth_part('Thigh / lower cuff',[(-188,-77,58,39),(-183,-71,68,46),(-168,-69,70,47),(-162,-68,66,45)],black,thigh)
    knee=link('knee');hub(knee,0,39,0,37,True)
    smooth_part('Knee / violet guard',[(-50,40,12,19),(-43,39,23,30),(-12,39,30,38,.82),(14,41,28,39),(32,41,16,31),(36,38,11,19)],violet,knee)
    smooth_part('Shin / dark base',[(-255,1,30,29),(-222,3,38,34),(-128,4,44,41),(-82,2,46,43),(-51,6,41,40),(-46,6,35,33)],basalt,knee)
    smooth_part('Shin / ceramic fairing',[(-246,19,20,14),(-239,20,27,24,.74),(-225,20,30,28,.74),(-195,21,34,32,.76),(-114,24,42,40,.75),(-76,24,44,41,.76),(-58,24,45,38,.78),(-54,24,40,31)],ice,knee)
    for k in [0,1]:
        hose('Calf / service line',[mm((x,s*y,z)) for x,y,z in [(-27,19,-68),(-43-k*8,21,-122),(-46-k*8,20,-179),(-20,14,-261)]],.0039,soft,knee)
    hub(link('ankle_pitch'),-4,22,0,19)
    foot=link('ankle_roll')
    box('Sole / grip',(39,0,-23),(209,80,20),soft,foot,7)
    box('Toe / structural',(91,0,-4),(100,78,45),basalt,foot,14,(0,.097,0))
    box('Heel / lock',(-46,0,0),(40,73,39),basalt,foot,9)
    box('Heel / purple insert',(-64,0,-3),(5,49,7),violet,foot,2.2)

def unit(key,offset=0,yaw=0,stage=True):
    old=set(bpy.data.objects);oldcols=set(bpy.data.collections)
    b=ody.rig()
    for o in set(bpy.data.objects)-old:
        if o.type=='MESH':
            if o.name.startswith('G1 / torso_link') or 'shoulder_pitch_link' in o.name or 'shoulder_roll_link' in o.name:
                o.hide_render=True;o.hide_set(True)
            o.data.materials[0]=soft if 'hand' in o.name or 'ankle_roll' in o.name else black
    head(b['torso_link']);torso(b)
    collection('05   /   Limbs')
    for q in [-1,1]:limbs(b,q)
    container=bpy.data.collections.new('VESPER   /   V03   •   '+key)
    scene.collection.children.link(container)
    for col in set(bpy.data.collections)-oldcols-{container}:
        container.children.link(col);scene.collection.children.unlink(col)
    if stage:
        root=bpy.data.objects.new('Turntable '+key,None);container.objects.link(root)
        root.location=(0,offset,0);root.rotation_euler.z=yaw
        for o in b.values():o.parent=root
    bpy.context.view_layer.update()
    assert not any(o.type=='FONT' for o in container.all_objects)
    return b,container

def studio():
    collection('07  /  Studio')
    floorpaint=mat('Floor finish',(.028,.029,.043),.53,.335,167)
    bg=mat('Cyclorama',(.016,.017,.024),.13,.64)
    block('Floor',(0,0,-.031),(13,22,.062),floorpaint)
    block('Sweep',(-2.050,0,3),(.1,30,8),bg)
    area('Key',(1.65,-1.19,2.89),(0,0,.98),63,1.04,1.38,(1,.855,.837))
    area('High strip',(-.18,0,2.35),(0,0,.81),24,.52,3.27,(.965,.96,1.))
    area('Horizon',(2.32,.82,1.20),(0,0,1),9,1.35,.12,(.864,.872,1))
    area('Blue edge',(-.99,-1.29,1.66),(0,0,.89),53,.25,1.98,(.41,.53,1))
    area('Violet edge',(-.99,1.84,1.6),(0,0,1),87,.27,2.18,(.506,.237,1.))
    area('Poster / light',(-.99,0,.93),(-2.05,0,.77),17,.36,3,(.27,.256,.445))
    area('Portrait / bounce',(1.15,1.8,1.71),(0,0,1.20),18,.47,1.89,(.95,.99,1))
    area('Low bounce',(1.5,-.22,.14),(0,0,.41),6.5,.32,2.4,(.65,.61,1))
    scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.081,.091,.135,1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value=.18
    scene.use_nodes=True
    nt=scene.node_tree;nt.nodes.clear()
    source=nt.nodes.new('CompositorNodeRLayers');glow=nt.nodes.new('CompositorNodeGlare')
    glow.glare_type='FOG_GLOW';glow.quality='HIGH'
    glow.inputs['Threshold'].default_value=1.69;glow.inputs['Strength'].default_value=.40;glow.inputs['Size'].default_value=.43
    final=nt.nodes.new('CompositorNodeComposite')
    nt.links.new(source.outputs[0],glow.inputs[0]);nt.links.new(glow.outputs[0],final.inputs[0])
def ortho(name,target,w,delta=(5,0,.03)):
    c=camera(name,Vector(target)+Vector(delta),target,70);c.data.type='ORTHO';c.data.ortho_scale=w;return c
def render(c,frame,file,w,h,n):
    scene.camera=c;scene.frame_set(frame);scene.render.resolution_x=w;scene.render.resolution_y=h
    scene.cycles.samples=n;scene.render.filepath=str(OUT/(file+'.png'))
    print('RENDER',file,flush=True)
    bpy.ops.render.render(write_still=True)
def pin(c,frame,w,h,file):
    scene.camera=c;scene.frame_set(frame)
    scene.render.resolution_x=w;scene.render.resolution_y=h
    scene.render.filepath='//renders/ODY-'
    scene.cycles.samples=48
    for a in bpy.context.screen.areas:
        if a.type=='VIEW_3D':
            sp=a.spaces.active;sp.region_3d.view_perspective='CAMERA';sp.region_3d.view_camera_zoom=7
            sp.shading.color_type='MATERIAL';sp.shading.show_cavity=True;sp.shading.cavity_type='WORLD'
            sp.overlay.show_overlays=False;sp.clip_start=.01;sp.clip_end=650
    for label,idx in [('Stand',1),('Ready',46),('Inspect',88),('Reach',143),('Return',198),('Home',241)]:
        scene.timeline_markers.new(label,frame=idx)
    bpy.data.texts.new('UNITREE LICENSE').write((ROOT/'assets/unitree_g1/LICENSE').read_text(encoding='utf-8-sig'))
    if 'bay' in args:bpy.data.texts.new('NASA Blue Marble / source').write((ROOT/'assets/earth_source.txt').read_text(encoding='utf8'))
    bpy.data.texts.new('ABOUT').write('ODYSSEY / ODY-01     •     VESPER V03\n\nThe armour is visual only. The G1 body transforms are sampled from an untrained MuJoCo servo rehearsal. 25 fps, 1–251 inclusive. The visor follows the torso. No physical sensors, grasping or orbital dynamics are added. Use F12 for Cycles.\n\nUnitree Robotics G1 mechanical parts via MuJoCo Menagerie. See included license.\n')
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/(file+'.blend')),compress=True)
scene.frame_set(49)
scene.cycles.denoiser='OPTIX' if scene.cycles.device=='GPU' else 'OPENIMAGEDENOISE'
scene.render.use_persistent_data=True;scene.cycles.max_bounces=4

if 'portrait' in args:
    b,g=unit('B')
    studio()
    close=camera('Face',(1.223,-.71,1.192),(.018,0,1.188),68,9)
    bodyCam=camera('Torso',(1.56,-.90,1.13),(0,0,1.046),51,10)
    render(close,49,'HeadTest',1190,720,16)
    render(bodyCam,48,'TorsoTest',1100,800,14)
    for idx,yaw in enumerate([0,pi/2,pi]):
        b['pelvis'].parent.rotation_euler.z=yaw
        render(ortho('Axis',(0,0,.694),1.53,(6,0,.10)),1,'Form'+str(idx),591,900,10)

def station(key):
    import dock
    import bay
    b,group=unit(key,stage=False)
    old=set(bpy.data.objects)
    cameras=dock.build_bay()
    cargo=mat('Asteria / smoked violet',(.096,.049,.206),.53,.291,144,coat=.14)
    cool=mat('Asteria / cool strip',(.354,.385,.78),.05,.25,light=3.56)
    lt=mat('Asteria / proximity',(.47,.149,.94),.04,.2,light=3.1)
    swaps={bay.oxide:cargo,bay.yellow:frost,orange:plum,amber:lt,bay.amber2:lt,bay.cold:cool,cyan:cool}
    processed=set()
    for o in set(bpy.data.objects)-old:
        if o.type not in ('FONT','CURVE','MESH') or o.data in processed:continue
        processed.add(o.data)
        for idx,current in enumerate(o.data.materials):
            if current in swaps:o.data.materials[idx]=swaps[current]
    for o in scene.objects:
        if o.type!='LIGHT':continue
        if o.name.startswith('Starboard'):
            o.data.color=(1,.864,.928);o.data.energy=25
        if o.name.startswith('Grazing'):
            o.data.color=(.435,.11,1);o.data.energy=31;o.name='Violet rim'
        if o.name.startswith('Aft'):
            o.data.color=(.59,.774,1);o.data.energy=178
        if o.name.startswith('Cargo status'):
            o.data.color=(.50,.267,1);o.data.energy=28
        if o.name.startswith('Outboard'):
            o.data.color=(.59,.46,1);o.data.energy=24
    collection('13  /  ODYSSEY    •    Portrait')
    area('Chassis / white card',(1.17,-.75,.67),(0,0,.51),6,.72,.54,(.91,.91,1))
    area('Shoulders / edge',(-.44,1.02,1.42),(0,0,.95),11,.23,1.32,(.78,.67,1))
    cameras['Face']=camera('07  /  HELMET',(1.137,-.489,1.192),(.01,-.019,1.202),64,9)
    cameras['Cover']=camera('08  /  LIFTOFF',(1.745,-.923,.893),(.0,-.033,1.037),49,6.7)
    cameras['Tower']=camera('09  /  BODY',(2.68,-1.035,.734),(.0,.0,.7),62,8)
    cameras['Near']=camera('10  /  SIGNAL',(1.511,-.696,1.016),(.002,-.05,1.139),60,7.6)
    for n in scene.node_tree.nodes:
        if n.type=='GLARE':
            n.inputs['Threshold'].default_value=1.47;n.inputs['Strength'].default_value=.55
    scene.name='ASTERIA  /  '+styles[key]
    scene['Visual study']=key+'   /   '+styles[key]+'  •  ODY-01 visual geometry only'
    scene['Credit']='Unitree G1 via MuJoCo Menagerie, BSD-3-Clause. Earth surface NASA GSFC SVS / Blue Marble.'
    return cameras

sel=next((k for k in args if k in styles),'B')
if 'bay' in args:
    cams=station(sel)
    name=styles[sel]
    if 'save' in args:pin(cams['Cover'],94,3200,1800,'ODY01_'+name)
    if 'draft' in args:
        for n,fr,w,h in [('Cover',94,1280,720),('Face',49,1568,882),('Tower',48,630,900),('Near',92,1200,650)]:
            render(cams[n],fr,name+'_'+n+'_trial',w,h,12)
    elif 'final' in args:
        for n,fr,w,h in [('Cover',94,3840,2160),('Face',49,2880,1620),('Tower',48,2100,3000),('Near',92,3200,1740),('Bay',150,3200,1800)]:
            if len([a for a in args if a in cams]) and n not in args:continue
            render(cams[n],fr,name+'_'+n,w,h,42 if n!='Face' else 52)
if 'sheet' in args:
    stages=[]
    for num,yaw in enumerate([0,pi/2,pi]):
        root,group=unit(sel,(num-1)*.665,yaw)
        stages.append(root['pelvis'].parent)
    studio()
    c=ortho('Angles / F R B',(0,0,.699),2.091,(6,0,0))
    render(c,1,styles[sel]+'_Ortho'+('_trial' if 'draft' in args else ''),1360 if 'draft' in args else 3264,1000 if 'draft' in args else 2400,10 if 'draft' in args else 40)
    for index,(a,ref) in enumerate(zip((0,.73,pi/2),stages)):
        ref.location.y=(index-1)*.492;ref.rotation_euler.z=a
    heads=ortho('Profile / optical assembly',(0,0,1.178),1.468,(6,0,.06))
    if 'draft' in args:render(heads,1,'Profile_test',1590,553,14)
    else:render(heads,1,'Profile',3456,1200,32)
    if 'save' in args:pin(heads,1,3456,1200,'Profile')

if 'spin' in args:
    b,group=unit(sel)
    stage=b['pelvis'].parent
    scene.frame_set(1)
    for o in b.values():
        P=o.location.copy();Q=o.rotation_quaternion.copy()
        o.animation_data_clear();o.location=P;o.rotation_quaternion=Q
    studio()
    scene.camera=ortho('Inspection turntable',(0,0,.70),1.536,(6,0,.41))
    for idx,a in ((1,0),(73,2*pi)):
        stage.rotation_euler.z=a;stage.keyframe_insert(data_path='rotation_euler',frame=idx,index=2)
    for curve in stage.animation_data.action.fcurves:
        for k in curve.keyframe_points:k.interpolation='LINEAR'
    scene.render.resolution_x=840;scene.render.resolution_y=1200;scene.frame_start=1;scene.frame_end=72
    scene.render.image_settings.file_format='JPEG';scene.render.image_settings.quality=95
    scene.render.filepath=str(OUT/'spin'/'azimuth_')
    scene.cycles.samples=14;scene.cycles.use_adaptive_sampling=False;scene.cycles.max_bounces=3
    scene.render.use_overwrite=True
    def completed(sc):
        if sc.frame_current%12==0:print('AZIMUTH',sc.frame_current,flush=True)
    bpy.app.handlers.render_write.append(completed)
    scene.frame_set(1)
    bpy.ops.render.render(animation=True)
