"""Look development for the ASTERIA terrace substation. Geometry stays in the physics frame."""
from pathlib import Path
import sys,math,random,json
import numpy as np
import bpy,bmesh
from mathutils import Vector,Matrix,Quaternion
Z=Vector((0,0,1))
F=Path(__file__).resolve().parent
META=json.loads((F/'plan.json').read_text())
ORG=Vector(META['origin']);ANCHOR=ORG+Vector(META['cabinet'])
def material(name,color,metal=.45,rough=.4,patina=False):
    m=bpy.data.materials.new(name);m.diffuse_color=(*color,1.);m.use_nodes=True
    t=m.node_tree;p=t.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(*color,1.);p.inputs['Metallic'].default_value=metal;p.inputs['Roughness'].default_value=rough
    if patina:
        g=t.nodes.new('ShaderNodeTexCoord');noise=t.nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value=6.;noise.inputs['Detail'].default_value=5.;noise.inputs['Roughness'].default_value=.72
        t.links.new(g.outputs['Object'],noise.inputs[0])
        ramp=t.nodes.new('ShaderNodeValToRGB');a,b=ramp.color_ramp.elements
        a.position=.268;a.color=(.048,.026,.019,1.);b.position=.58;b.color=(*color,1.)
        t.links.new(noise.outputs[0],ramp.inputs[0]);t.links.new(ramp.outputs[0],p.inputs['Base Color'])
        bump=t.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.28;bump.inputs['Distance'].default_value=.00135
        t.links.new(noise.outputs[0],bump.inputs['Height']);t.links.new(bump.outputs[0],p.inputs['Normal'])
    return m
def emit(name,col):
    m=material(name,tuple(.056*x for x in col),.27,.33)
    p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Emission Color'].default_value=(*col,1)
    return m,p.inputs['Emission Strength']
def obj(name,mesh):
    o=bpy.data.objects.new(name,mesh);GROUP.objects.link(o)
    return o
def box(name,pos,size,mat,bevel=.0,parent=None,cyl=False):
    mesh=bpy.data.meshes.new(name);bm=bmesh.new()
    if cyl:bmesh.ops.create_cone(bm,cap_ends=True,cap_tris=False,segments=32,radius1=size[0],radius2=size[0],depth=2*size[1])
    else:bmesh.ops.create_cube(bm,size=2.,matrix=Matrix.Diagonal(Vector([*size,1.])))
    bm.to_mesh(mesh);bm.free();mesh.materials.append(mat)
    ob=obj(name,mesh);ob.location=pos;ob.rotation_mode='QUATERNION'
    if parent:ob.parent=parent
    if bevel:
        beveler=ob.modifiers.new('Worn edges','BEVEL');beveler.width=bevel;beveler.segments=3;beveler.harden_normals=True
    return ob
def wire(name,points,radius,mat):
    c=bpy.data.curves.new(name,'CURVE');c.dimensions='3D';c.bevel_depth=radius;c.bevel_resolution=3
    f=c.splines.new('BEZIER');f.bezier_points.add(len(points)-1)
    for p,v in zip(f.bezier_points,points):
        p.co=ANCHOR+Vector(v);p.handle_left_type='AUTO';p.handle_right_type='AUTO'
    c.materials.append(mat);return obj(name,c)
def light(name,pos,point,color,power,size):
    g=bpy.data.lights.new(name,'AREA');g.shape='DISK';g.size=size;g.color=color;g.energy=power
    o=obj(name,g);o.location=ANCHOR+Vector(pos);o.rotation_euler=(Vector(point)-Vector(pos)).to_track_quat('-Z','Y').to_euler()
    return g
def clean():
    # Clear loose props confined to the approach lane. Do not alter the deck.
    for name in ('Loose fragments','Oxalis and wild grass','Timetables'):
        o=bpy.data.objects.get(name)
        if not o:continue
        bm=bmesh.new();bm.from_mesh(o.data);remove=set()
        for v in bm.verts:
            p=o.matrix_world@v.co
            if ORG.x-.5<p.x<ANCHOR.x+.4 and abs(p.y-ORG.y)<.62:remove.add(v)
        q=list(remove)
        while q:
            v=q.pop()
            for e in v.link_edges:
                other=e.other_vert(v)
                if other not in remove:remove.add(other);q.append(other)
        bmesh.ops.delete(bm,geom=list(remove),context='VERTS');bm.to_mesh(o.data);bm.free();o.data.update()
def pixels(name,pieces,mat):
    if not pieces:return
    v=[];faces=[]
    for center,width,height in pieces:
        i=len(v);v.extend([center+width*a+height*b for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        faces.append((i,i+1,i+2,i+3))
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(v,[],faces);mesh.materials.append(mat);o=obj(name,mesh)
    o.visible_shadow=False
    return o
def district(mats):
    rng=random.Random(87105)
    batches=[[] for _ in mats]
    for ob in list(bpy.context.scene.objects):
        if not ob.name.startswith(('Terraces ','Hanging gardens','Rail deck','Twin exchange','Orbital tram terraces','Crescent mansions','Hillside relay','Arcades','Exterior servicing','Power droppers')):continue
        M=ob.matrix_world;R=M.to_3x3()
        for p in ob.data.polygons:
            if len(p.vertices)!=4 or p.area<2.0:continue
            n=R@p.normal
            if n.y>-.32:continue
            c=M@p.center
            if c.y<80 or c.z/c.y<-.04 or c.z/c.y>.462 or abs(c.x/c.y)>.94:continue
            vs=[M@ob.data.vertices[j].co for j in p.vertices]
            u=vs[1]-vs[0];v=vs[3]-vs[0]
            if abs(u.normalized().z)>abs(v.normalized().z):u,v=v,u
            lu=u.length;lv=v.length
            if min(lu,lv)<.9 or rng.random()>.52:continue
            zone=0 if ob.name.startswith('Rail deck') else 1 if c.y<210 else 2 if c.y<330 else 3 if c.y<560 else 4 if c.y<750 else 5
            for j in range(min(25,max(1,round(lv/3.65)))):
                y=(j+.5)/min(25,max(1,round(lv/3.65)))-.5
                if rng.random()>.74:continue
                nx=min(21,max(1,round(lu/4.)))
                for k in range(nx):
                    if rng.random()<.5:continue
                    x=(k+.5)/nx-.5
                    a=u.normalized()*min(lu/nx*.41,max(.41,c.y*.00165))
                    b=v.normalized()*min(lv*.32,max(.14,c.y*.00055))
                    batches[zone].append((c+n*.095+u*x+v*y,a,b))
    for j,b in enumerate(batches):pixels('Relit windows %d'%j,b,mats[j])
    print('Window banks',list(map(len,batches)),flush=True)
def build(s):
    global GROUP
    GROUP=bpy.data.collections.new('Service alcove / 12');s.collection.children.link(GROUP)
    clean()
    stone=material('Faded enamel',(.29,.355,.372),.43,.408,True)
    gun=material('Weatherproof chassis',(.052,.075,.091),.62,.41,True)
    gasket=material('Rubber',(.014,.018,.022),.22,.56)
    edge=material('Machined edge',(.298,.355,.396),.75,.31)
    br=material('Tarnished brass',(.337,.16,.039),.66,.43,True)
    amber=material('Old ochre',(.9,.29,.037),.41,.385,True)
    lever=material('Bakelite breaker',(.779,.08,.017),.29,.315)
    cold=material('Blue ceramic',(.10,.17,.23),.16,.25)
    pilot,signal=emit('Mains indicator',(1.,.56,.155));wiremat,skirt=emit('First bus',(1.,.472,.194))
    switch,under=emit('Backlight',(1.,.729,.414))
    city=[emit(f'District {j}',(1.,.51+.052*(j%3),.184+.07*(j%3))) for j in range(6)]
    district([a for a,b in city])
    props={}
    for a in META['scene']:
        n=a['name'];k=n[4:];size=a['size'];cyl=a['kind']=='cylinder'
        mat=pilot if k.startswith('lamp') else amber if k=='door_pad' else lever if k=='lever_pad' else edge if cyl or k.startswith('rail') or k=='stem' else gasket if k.startswith('vent') else gun if k in ('label','sill','top','back') else stone
        props[n]=box(n,(0,0,0),size,mat,min(.0031,min(size[:2] if cyl else size)*.36),cyl=cyl)
    def add(label,xyz,sz,mat,r=.0009):return box(label,ANCHOR+Vector(xyz),sz,mat,r)
    # The working faces stay flush. Knurling and machining marks are recessed from contact.
    for sign in (-1,1):
        for zz in (.059,.684,1.316,1.553):
            screw=add('Steel captive bolt',(.0315,sign*.301,zz),(.003,.008,.008),edge,.0025)
            add('Socket',(.0283,sign*.301,zz),(.0002,.004,.001),gasket,.0002)
        add('Clasp',(.022,sign*.301,1.424),(.009,.011,.071),gun,.003)
        for j in range(7):
            add('Flank rib',(.123,sign*.376,.242+.053*j),(.068,.003,.008),gun,.002)
        for j in range(4):add('Gland',(.128,sign*.374,.938+.065*j),(.075,.0025,.008),gun,.002)
        for zz in (.039,1.58):add('Reinforcement',(.13,sign*.377,zz),(.122,.005,.009),edge,.002)
    for zz in (.54,.67,1.273,1.513):add('Panel seam',(.033,0,zz),(.001,.276,.0015),gasket)
    for j in range(13):
        add('Drain notch',(.029,-.24+.04*j,.095),(.005,.013,.004),gasket)
    for sg in (-1,1):
        add('Return',(.204,sg*.215,.989),(.007,.026,.155),gun)
        for j in range(3):
            add('Copper busbar',(.193,sg*(.189+.031*j),.994),(.006,.007,.13),br)
        for zz in (.872,1.064):add('Coupler',(.183,sg*.221,zz),(.018,.051,.014),cold,.002)
        for k in range(3):
            wire('Harness',[(.188,sg*(.18+.019*k),1.073),(.159,sg*(.207+.015*k),1.156),(.14,sg*(.234+.017*k),1.226)],.006,br if k==1 else gasket)
    for n in ('cab_door_pad','cab_lever_pad'):
        ob=props[n];size=next(a['size'] for a in META['scene'] if a['name']==n)
        for i in range(-4,5):box('Grip',(-size[0],size[1]*i*.175,0.),(.00022,.0018,.021),br if n=='cab_door_pad' else gun,.00015,parent=ob)
    for j in range(4):
        add('Grommet',(.027,-.18+.12*j,1.383),(.0045,.047,.027),gasket,.003)
    add('Service light',(.064,-.015,1.189),(.019,.236,.001),switch)
    # Raised voltage pictogram below the hinge, safely outside the reaching corridor.
    for a,b in [((.0,.696),(-.049,.607)),((-.049,.607),(.049,.607)),((.049,.607),(.0,.696))]:
        diff=Vector((0.,b[0]-a[0],b[1]-a[1]));mid=(.032,(a[0]+b[0])/2,(a[1]+b[1])/2)
        ob=add('Warning chevron',mid,(.001,.0022,diff.length/2),amber,.0005);ob.rotation_quaternion=diff.to_track_quat('Z','Y')
    for k in range(3):
        wire('Feeder',[(.205,.22+k*.05,.35),(.315,.238+k*.05,.12),(.495,.31+k*.05,.024),(.85,.63+k*.08,.023),(.89,.91+k*.11,.023),(.75,2.31+k*.1,.024),(.93,4.55,.045)],.016,[gasket,br,gun][k])
    for j in range(20):
        add('Floor conduit',( .425,j*.2+.06,.011),(.036,.099,.009),gun,.003)
        add('Cable core',(.422,j*.2+.06,.0205),(.009,.085,.001),wiremat)
    for sgn in (-1,1):
        for j in range(13):
            add('Threshold paint',(-2.61+j*.212,sgn*.645,.0017),(.063,.005,.00035),br,.00025)
    # Real emitters only change as a consequence of the recorded switch event.
    key=light('Emergency bounce',(-1.81,-2.69,2.62),(-.65,0,1.06),(.42,.68,1.),57.,2.3)
    rim=light('Cold rim',(-.32,.87,2.36),(-.46,0,1.),(.52,.77,1.),28.,1.7)
    light('Residual bay light',(-.4,.03,1.84),(0.,0,1.),(1.,.353,.102),4.5,.84)
    panel=light('Station energised',(-.073,.016,1.309),(-.66,.0,1.),(1.,.446,.151),0.,.67)
    wash=light('Platform lights',(-.95,1.65,3.1),(-1.3,.1,0.),(1.,.59,.25),0.,2.4)
    near=light('Reflector',(.19,-2.2,1.87),(-.6,.36,.8),(1.,.57,.316),0.,1.4)
    window=light('East rail',(.68,3.44,2.6),(.6,2.3,.01),(1.,.43,.119),0.,1.45)
    def ramp(t,a,width=.135):
        v=max(0.,min(1.,(t-a)/width));return v*v*(3.-2.*v)
    def power(frame,on,bake=False):
        dt=(frame-META['power_frame'])*.04 if on else -10.
        def setkey(val,label,x):
            setattr(val,label,x)
            if bake:val.keyframe_insert(label,frame=frame+1)
        setkey(signal,'default_value',0. if not on else 12.)
        setkey(under,'default_value',6.*ramp(dt,.08))
        setkey(skirt,'default_value',6.*ramp(dt,.76))
        for i,(_,m) in enumerate(city):setkey(m,'default_value',(7.+3.*i)*ramp(dt,[1.8,2.9,4.1,5.5,6.9,8.2][i],.46))
        for obj0,v in ((panel,10.*ramp(dt,.04)),(wash,92.*ramp(dt,1.77)),(near,74.*ramp(dt,.81)),(window,259.*ramp(dt,2.9))):
            setkey(obj0,'energy',v)
    return [props[a['name']] for a in META['scene']],power
