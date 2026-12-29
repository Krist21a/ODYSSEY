from foundry import *
hull=mat('Station / chalk panels',(.393,.445,.49),.58,.34,9)
satin=mat('Station / blue alloy',(.17,.22,.27),.74,.32,18)
deck=mat('Deck / high endurance',(.087,.13,.163),.79,.295,36)
deck2=mat('Deck / anodized plate',(.125,.167,.199),.76,.33,19)
mark=mat('Deck / ivory',(.78,.81,.8),.21,.41,74)
oxide=mat('Station / rescue orange',(.80,.129,.022),.43,.34,17)
navy=mat('Station / basalt',(.029,.046,.072),.59,.295,23)
cold=mat('Argon',(.13,.62,1.),.18,.2,light=4)
amber2=mat('Beacon',(1,.226,.019),.1,.2,light=9)
stars=mat('Stellar points',(.56,.72,1),0,.4,light=3)
yellow=mat('Hazard / ochre',(.97,.40,.026),.38,.35,22)
def planet():
    collection('12   /   Earth    •    NASA Blue Marble + atmospheric limb')
    m=bpy.data.materials.new('Biosphere | Blue Marble / procedural cloud layer')
    m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;n.clear()
    def node(t,x,y):
        o=n.new(t);o.location=x,y;return o
    def ramp(inp,x,y,arr):
        o=node('ShaderNodeValToRGB',x,y);r=o.color_ramp
        r.elements.remove(r.elements[1])
        for i,(pos,v) in enumerate(arr):
            el=r.elements.new(pos) if i else r.elements[0];el.position=pos;el.color=(*v,1.)
        l.new(inp,o.inputs[0]);return o.outputs[0]
    coord=node('ShaderNodeTexCoord',-1350,0)
    ocean=node('ShaderNodeTexImage',-1050,470)
    ocean.image=bpy.data.images.load(str(ROOT/'assets/earth.png'))
    l.new(coord.outputs['UV'],ocean.inputs[0])
    land=node('ShaderNodeMixRGB',-715,525);land.blend_type='ADD'
    land.inputs[0].default_value=1;land.inputs[2].default_value=(.003,.058,.155,1)
    l.new(ocean.outputs[0],land.inputs[1])
    cloud=node('ShaderNodeTexNoise',-1070,10)
    cloud.inputs['Scale'].default_value=24;cloud.inputs['Detail'].default_value=11
    cloud.inputs['Roughness'].default_value=.633;cloud.inputs['Distortion'].default_value=.91
    l.new(coord.outputs['Generated'],cloud.inputs['Vector'])
    mask=ramp(cloud.outputs['Fac'],-828,80,[(.407,(0,0,0)),(.487,(.055,.055,.055)),(.545,(.58,.58,.58)),(.617,(1,1,1))])
    comp=node('ShaderNodeMixRGB',-486,280);comp.inputs[2].default_value=(.67,.82,1,1)
    l.new(mask,comp.inputs[0]);l.new(land.outputs[0],comp.inputs[1])
    view=node('ShaderNodeLayerWeight',-851,-340);view.inputs['Blend'].default_value=.5
    glow=ramp(view.outputs['Facing'],-567,-215,[(0,(0,0,0)),(.36,(.002,.023,.048)),(.65,(.018,.094,.24)),(.82,(.03,.30,.80)),(.947,(.21,.77,1.6)),(.99,(1.0,1.87,2.13))])
    total=node('ShaderNodeMixRGB',-135,186);total.inputs[0].default_value=1.;total.blend_type='ADD'
    l.new(glow,total.inputs[2]);l.new(comp.outputs[0],total.inputs[1])
    out=node('ShaderNodeOutputMaterial',402,153)
    em=node('ShaderNodeEmission',153,145);em.inputs[1].default_value=.91
    l.new(total.outputs[0],em.inputs[0]);l.new(em.outputs[0],out.inputs[0])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=400,ring_count=240,radius=52,location=(-66,17,-43.65))
    o=bpy.context.object;o.name='EARTH  /  compositional scale';o.rotation_euler=(.84,.98,1.72)
    for c in tuple(o.users_collection):c.objects.unlink(o)
    coll_now=bpy.data.collections['12   /   Earth    •    NASA Blue Marble + atmospheric limb'];coll_now.objects.link(o)
    for f in o.data.polygons:f.use_smooth=True
    o.data.materials.append(m);o.visible_shadow=False;o.visible_diffuse=False
    o['credit']='NASA GSFC Scientific Visualization Studio, Reto Stöckli and Robert Simmon. Clouds and limb are procedural.'
    atmos=bpy.data.materials.new('Atmosphere | grazing scattering');atmos.use_nodes=True
    n=atmos.node_tree.nodes;l=atmos.node_tree.links;n.clear()
    view=node('ShaderNodeLayerWeight',-820,0)
    strength=ramp(view.outputs['Facing'],-565,0,[(0,(0,0,0)),(.809,(.30,.96,2.2)),(.830,(.03,.30,.87)),(.873,(.004,.067,.18)),(.956,(.003,.009,.025)),(1,(0,0,0))])
    glow=node('ShaderNodeEmission',-280,0)
    l.new(strength,glow.inputs[0])
    trans=node('ShaderNodeBsdfTransparent',-280,150);score=node('ShaderNodeAddShader',-25,40)
    l.new(trans.outputs[0],score.inputs[0]);l.new(glow.outputs[0],score.inputs[1])
    out=node('ShaderNodeOutputMaterial',210,80);l.new(score.outputs[0],out.inputs[0])
    atm=o.copy();atm.data=o.data.copy();atm.name='Earth | upper limb';coll_now.objects.link(atm)
    atm.scale=(1.018,)*3;atm.data.materials[0]=atmos
    # Near-side fog must taper to transparent over the centre of the disc.
    strength.node.color_ramp.elements.new(.80).color=(0,0,0,1)
    v=[];f=[]
    rng=random.Random(416)
    for j in range(2100):
        x=-108;y=rng.uniform(-80,180);z=rng.uniform(-28,125);r=rng.uniform(.019,.089)
        i=len(v);v.extend([(x,y-r,z),(x,y,z-r),(x,y+r,z),(x,y,z+r)]);f.append((i,i+1,i+2,i+3))
    field=mesh('Deep sky / orientation only',v,f,stars)
    field.visible_shadow=False;field.visible_diffuse=False
    # exterior forward truss and antenna
    for k in range(2):
        x=-10.5-k*.68
        for i in range(15):
            a=(x,-2+i*1.06,3.93+i*.14)
            b=(x,a[1]+1.06,a[2]+.14)
            for off in [0,.34]:
                rail('Structural chord',(x,a[1],a[2]+off),(x,b[1],b[2]+off),.038,titan)
            rail('Strut',(x,a[1],a[2]+.34*(i%2)),(x,b[1],b[2]+.34*((i+1)%2)),.017,bone)
            if not k:
                rail('Chord tie',a,(x-.68,a[1],a[2]),.02,dark)
                if i%3==0:block('Nav',a,(.099,.12,.07),amber,.02)
    for k in range(2):
        for i in range(5):
            y=-4.94+i*1.084+k*14.2
            block('Photovoltaics',(-11.1,y,3.78),(.075,1.02,4.88),navy,.02,(-.17,-.33,0))
            for j in range(6):
                block('Array rib',(-11.06-.275*(j-2.5),y+.143*(j-2.5),3.78+.797*(j-2.5)),(.08,1.04,.018),titan,.003,(-.17,-.33,0))

def floor():
    collection('06   /   CARGO-03    •    deck, channels and hard points')
    block('Subfloor',(.0,.5,-.13),(9.4,10,.18),void)
    for i in range(-4,5):
        for j in range(-4,6):
            x=i*.915;y=j*.92
            block('Load deck',(x,y,-.029),(.906,.910,.058),deck if (i-j)%3 else deck2,.008)
            for s in [-1,1]:
                block('Screw channel',(x+.407*s,y,.00005),(.004,.82,.00008),navy)
                if abs(i)<3 and abs(j)<4:
                    for u in [-1,1]:
                        block('Lifting point',(x+s*.376,y+u*.349,0),(.049,.118,.0015),dark,.0005)
                        block('Folding pull',(x+s*.376,y+u*.349,.001),(.017,.098,.002),titan,.0007)
                if i in (-2,1,3) or j in (-2,3):
                    for k in range(4):
                        block('Grip',(x+s*(.119+.053*k),y,.00065),(.019,.677,.002),navy,.0004)
    for q in [-1,1]:
        y=q*1.28
        block('Anchor runner',(0,y,.001),(7.5,.184,.006),rubber,.002)
        for k in [-1,1]:
            block('Track',(0,y+.089*k,.005),(7.5,.011,.009),alu,.002)
            block('Painted stop',(0,y+.125*k,.001),(7.5,.022,.001),oxide)
        for j in range(-13,14):
            block('Runner hatch',(.266*j,y,.004),(.234,.101,.003),gun,.001)
            if j%4==0:block('Keeper',(.266*j,y,.007),(.146,.019,.005),lamp,.001)
        block('Safe envelope',(0,q*.616,.001),(2.72,.023,.001),mark)
        for i in range(-9,10):
            block('Docking ticks',(i*.124,q*.656,.001),(.007,.062 if i%3==0 else .026,.0012),mark)
    for x in [-1.37,1.37]:
        block('Alignment',(x,0,.001),(.027,1.25,.001),mark)
        for i in range(-6,7):block('Limited access',(x+.092,.09*i,.001),(.105,.051,.001),oxide,0,(0,0,-.45))
    for q in [-1,1]:
        for y in [-.33,.33]:
            block('Corner',(.31*q,y,.001),(.092,.012,.001),orange)
            block('Corner',(.355*q,y*.9,.001),(.012,.075,.001),orange)
    marking('03',(.77,-.012,.0015),.30,mark,orient='Z',scale=.8)
    marking('C A R G O     /     K E E P   C L E A R',(.999,-.02,.0015),.043,mark,orient='Z')
    # Vertical white and amber service strips along aft sill
    for i in range(-5,7):
        block('Vent bay',(-2.78,i*.71,.012),(.225,.70,.033),dark,.004)
        for j in range(11):block('Slot',(-2.78,i*.71+(j-5)*.058,.03),(.187,.017,.01),titan,.002)
        block('Sill',(-2.995,i*.71,.028),(.035,.63,.022),lamp,.004)
def pane(x,y,z,w,h,d,r,th,m,name):
    def ring(w,h,r):
        return [(y+a,z+b) for a,b in [(-w+r,-h),(w-r,-h),(w,-h+r),(w,h-r),(w-r,h),(-w+r,h),(-w,h-r),(-w,-h+r)]]
    outer=ring(w,h,r)
    inner=ring(w-th,h-th,max(.018,r-.55*th))
    v=[(X,Y,Z) for X in (x-d*.5,x+d*.5) for row in (outer,inner) for Y,Z in row];f=[]
    for i in range(8):
        j=(i+1)%8
        f.extend([(i,j,j+16,i+16),(i+8,i+24,j+24,j+8),(i+16,j+16,j+24,i+24),(i,i+8,j+8,j)])
    return mesh(name,v,f,m,min(.015,th*.18,d*.23))
def aft():
    collection('07   /   CARGO-03    •    Earthside observation blister')
    y=1.54;z=1.97
    for i,(x,w,h,depth,r,d,m) in enumerate([(-3.92,3.42,1.985,.42,.81,.58,navy),(-3.66,3.33,1.935,.29,.76,.355,satin),(-3.495,3.24,1.835,.1,.68,.255,hull),(-3.418,3.125,1.72,.059,.61,.11,gun),(-3.389,3.087,1.692,.027,.596,.029,alu),(-3.923,2.87,1.442,.11,.54,.055,alu),(-4.01,2.846,1.42,.1,.52,.03,cold)]):
        pane(x,y,z,w,h,depth,r,d,m,'Viewport | pressure frame')
    block('Insulated header',(-3.65,1.55,4.22),(.37,7.2,1.26),navy,.04)
    block('Sill',(-3.56,1.55,.103),(.28,6.8,.19),satin,.025)
    for side in [-1,1]:
        for i in range(-11,12):
            yy=y+i*.208
            zz=z+side*1.65
            bolt((-3.374,yy,zz),.012,'X',None,titan)
        for iz in range(-4,5):
            bolt((-3.374,y+side*3.055,z+iz*.217),.012,'X',None,titan)
        for x,zz,m in [(-3.268,3.727,lamp),(-3.268,.232,cold)]:
            for k in [-1,0,1]:
                block('Edge grille',(x-.07,y+1.47*k,zz),(.162,1.44,.086),void,.013)
                block('Edge guide',(x+.017,y+1.47*k,zz),(.014,1.294,.021),m,.004)
        # skeletal compression column on each side of the circular pressure ring
        at=y+side*2.015
        block('Transom',(-3.888,at,z),(.16,.082,3.017),dark,.018)
        block('Transom reflective',(-3.792,at,z),(.034,.026,3.017),titan,.005)
        beam('Flying brace',(-3.29,y+side*2.84,.33),(-3.29,y+side*3.32,1.22),.22,.24,satin,.032)
        for k in range(7):
            block('Lock bracket',(-3.22,y+side*2.415,.252+.513*k),(.22,.132,.109),gun,.021) if k==0 else None
        rail('Safety rail',(-3.06,at-.94,.56),(-3.06,at+.94,.56),.019,orange)
        for i in [-1,1]:
            rail('Rail cleat',(-3.06,at+.87*i,.56),(-3.06,at+.87*i,.12),.019,gun)
    # modular overhead conduits and primary support
    for i in range(-6,8):
        block('Overhead tile',(-.06,i*.7,4.09),(7.85,.69,.15),satin,.018)
        for q in [-1,1]:
            block('Radiator',(-1.2*q,i*.7,3.968),(.67,.63,.073),gun,.013)
            block('Overhead batten',(-1.2*q,i*.7,3.91),(.14,.56,.047),lamp,.008)
    for q in [-1,1]:
        for k in range(5):
            rail('Feed line',(-2.64+q*.04,.0+q*(1.76+k*.141),3.6),(3.06,q*(1.76+k*.141),3.60),.049,oxide if k==2 else gun)
        for j in range(-3,4):
            block('Tie',(.9*j,q*2.04,3.60),(.09,.91,.21),titan,.014)
    for i in range(-2,3):
        block('Roof strut',(i*1.43,0,3.82),(.18,9.1,.24),navy,.02)
        for s in [-1,1]:
            beam('Knee strut',(i*1.43,s*3.0,3.78),(i*1.43,s*4.12,2.83),.18,.165,hull,.02)

def panels():
    collection('08   /   CARGO-03    •    power and life support')
    for q in [-1,1]:
        wall=empty('Return bulkhead',(-.01,4.63*q,0),(0,0,-q*pi/2))
        block('Wall core',(-.27,0,2.05),(.49,8.4,4.4),navy,.07,par=wall)
        for i in range(-4,5):
            yy=.89*i
            block('MLI seam',(.01,yy,1.85),(.09,.874,3.67),satin if i%2==0 else hull,.023,par=wall)
            for j in [0,1,2,3]:
                h=.5+j*.86
                block('Storage',(.115,yy,h),(.17,.75,.77),hull if (j+i)%3 else navy,.048,par=wall)
                block('Paddle grip',(.204,yy-.174,h+.17),(.025,.24,.057),dark,.009,par=wall)
                block('Dog',(.22,yy-.174,h+.17),(.025,.136,.019),titan,.006,par=wall)
                block('Position',(.207,yy+.165,h+.17),(.024,.099,.017),amber if j==1 else cyan,.002,par=wall)
                if i%3==0:
                    for y0 in range(-3,4):block('Air return',(.203,yy+y0*.059,h-.067),(.004,.025,.17),dark,.001,par=wall)
            if i%2==0:
                block('Service spine',(.20,yy+.406,1.93),(.27,.151,4.0),gun,.019,par=wall)
                block('Strip emitter',(.342,yy+.405,2.03),(.016,.045,2.76),lamp,.004,par=wall)
        for k in range(3):rail('Fire line',(.366,-3.8,.21+k*.084),(.366,3.8,.21+k*.084),.028,oxide if k==2 else gun,wall)
    for yy in [-2.43,5.45]:
        block('Spine core',(-3.64,yy,1.91),(.49,2.35,4.06),navy,.05)
        block('Service lock',(-3.265,yy,1.85),(.325,1.09,3.72),hull,.065)
        for k in [-1,1]:
            block('Pylon',(-3.04,yy+k*.645,1.96),(.66,.259,4.12),satin,.036)
            block('Line',(-2.69,yy+k*.645,1.90),(.042,.057,2.76),lamp,.007)
            for j in range(6):
                block('Yoke',(-2.83,yy+k*.645,.295+j*.629),(.40,.362,.079),dark,.014)
        block('Apron',(-3.063,yy,1.95),(.08,1.007,1.072),oxide,.013)
        marking('03',(-3.018,yy,2.05),.69,mark,scale=.82,depth=.002)
        marking('C A R G O',(-3.018,yy,1.65),.116,mark,depth=.002)
        for j in range(10):
            block('Exchanger',(-3.097,yy,.476+j*.083),(.037,.713,.035),dark,.005)
        for j in range(4):
            rail('Hydraulic riser',(-3.26,yy+.838+j*.127,.1),(-3.26,yy+.838+j*.127,3.92),.047,oxide if j==0 else titan)
    # foreground lateral service frame
    for sign in [-1,1]:
        block('High rail',(.12,2.86*sign,3.01),(7.11,.22,.43),dark,.029)
        for j in range(5):
            block('Apron bolt',(-2.52+j*1.25,2.86*sign,2.75),(.92,.13,.045),lamp,.009)
