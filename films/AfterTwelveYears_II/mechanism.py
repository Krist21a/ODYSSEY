"""Recessed switchboard fittings, in physical cabinet coordinates (m)."""
import bpy, math, random
from math import sin,cos,pi
from mathutils import Vector as V,Quaternion as Q
import fixture as f
def detailing(p,signal,under):
    A=f.ANCHOR
    def B(n,c,h,m,r=.001,parent=None):
        return f.box(n,V(c) if parent else A+V(c),h,m,r,parent=parent)
    def C(n,c,rad,depth,m,orient='X',parent=None,r=.0006):
        ob=f.box(n,V(c) if parent else A+V(c),(rad,depth,0),m,r,parent=parent,cyl=True)
        if orient=='X':ob.rotation_quaternion=Q((0,1,0),pi/2)
        elif orient=='Y':ob.rotation_quaternion=Q((1,0,0),pi/2)
        return ob
    def coat(name,rgb,metal,rough):
        m=f.material(name,rgb,metal,rough)
        t=m.node_tree;pr=t.nodes['Principled BSDF'];link=t.links.new;node=t.nodes.new
        g=node('ShaderNodeTexCoord')
        def grain(scale,detail):
            no=node('ShaderNodeTexNoise');no.inputs['Scale'].default_value=scale;no.inputs['Detail'].default_value=detail
            no.inputs['Roughness'].default_value=.712;link(g.outputs['Object'],no.inputs[0]);return no.outputs[0]
        ramp=node('ShaderNodeValToRGB');cr=ramp.color_ramp
        cr.elements[0].position=.22;cr.elements[0].color=(.027,.016,.009,1.)
        cr.elements[1].position=.7;cr.elements[1].color=(*[min(1,x*1.22) for x in rgb],1.)
        cr.elements.new(.38).color=(*[c*.62 for c in rgb],1.)
        link(grain(27,6),ramp.inputs[0]);link(ramp.outputs[0],pr.inputs['Base Color'])
        a=node('ShaderNodeMapRange');a.inputs['To Min'].default_value=rough*.47;a.inputs['To Max'].default_value=rough*1.52
        link(grain(83,4),a.inputs[0]);link(a.outputs[0],pr.inputs['Roughness'])
        bump=node('ShaderNodeBump');bump.inputs['Strength'].default_value=.32;bump.inputs['Distance'].default_value=.00016
        link(grain(715,3),bump.inputs['Height']);link(bump.outputs[0],pr.inputs['Normal'])
        return m
    body=coat('Dove grey vitreous enamel',(.29,.355,.35),.54,.338)
    iron=coat('Graphite cast aluminium',(.072,.096,.105),.69,.33)
    nickel=coat('Cold turned nickel',(.535,.573,.59),.88,.225)
    hot=coat('Oxidised copper',(.633,.235,.067),.79,.29)
    oxide=coat('Ochre safety shroud',(.89,.292,.025),.36,.34)
    red=coat('Vermilion phenolic',(.79,.044,.012),.22,.286)
    bone=coat('Porcelain and enamel',(.763,.714,.55),.14,.244)
    black=f.material('Gasket / EPDM',(.006,.009,.012),.06,.456)
    smoke=f.material('Smoked instrument lens',(.019,.052,.061),.51,.135)
    brass=coat('Cadmium plating',(.55,.34,.113),.83,.275)
    pulse=bpy.data.materials['Mains indicator'];ivory=bpy.data.materials['Backlight']
    def bolt(x,y,z,R=.006,mat=nickel,parent=None):
        C('Bolt seat',(x,y,z),R*1.32,R*.16,black,parent=parent,r=.00037)
        C('Shouldered cap',(x-R*.26,y,z),R,R*.21,mat,parent=parent,r=.00049)
        C('Socket recess',(x-R*.48,y,z),R*.455,.00012,black,parent=parent,r=.00008)
    def strip(n,x,a,b,hw,mat,th=.0006,parent=None):
        v=V((0,b[0]-a[0],b[1]-a[1]))
        ob=B(n,(x,(a[0]+b[0])/2,(a[1]+b[1])/2),(th,hw,v.length*.5),mat,min(.00036,th*.75),parent)
        ob.rotation_quaternion=Q((1,0,0),math.atan2(-v.y,v.z))
        return ob
    for n,ob in p.items():
        ob.data.materials[0]=pulse if n.startswith('cab_lamp') else iron if n in ('cab_back','cab_door','cab_base','cab_label','cab_head') else nickel if n in ('cab_rail_l','cab_rail_r','cab_axle','cab_hinge','cab_stem') else oxide if n=='cab_door_pad' else red if n=='cab_lever_pad' else black if 'vent' in n else body
    # Folded pressure shell and twin ribs. Side panel faces the tracking camera.
    for sg in (-1,1):
        B('Rebated spine',(.007,sg*.339,.796),(.017,.016,.785),iron,.006)
        B('Machined lip',(-.011,sg*.339,.794),(.002,.005,.727),nickel,.0014)
        B('Shock rail',(.115,sg*.382,.8),(.095,.009,.776),iron,.006)
        for zz,hh in ((.343,.294),(.936,.261),(1.405,.178)):
            B('Separating web',(.114,sg*.395,zz),(.087,.004,hh),black,.003)
            B('Side skin',(.114,sg*.4,zz),(.083,.004,hh-.004),body,.003)
            for x in (.049,.18):
                for i in (-1,1):C('Stud / flank',(x,sg*.405,zz+i*(hh-.023)),.006,.0026,nickel,'Y')
        for h in range(11):
            B('Vent well',(.116,sg*.405,.138+h*.039),(.052,.002,.011),black,.002)
            B('Pressed louvre',(.116,sg*.41,.142+h*.039),(.056,.006,.005),iron,.002).rotation_quaternion=Q((1,0,0),sg*.41)
        for i,y in enumerate((.044,.09,.136)):
            f.wire('Heavy feeder',[(.24,sg*.34,1.48),(.27,sg*.4,1.47-i*.032),(.19,sg*.435,1.285-i*.025),(y+.012,sg*.439,1.14),(y,sg*.439,.82),(y+.033,sg*.421,.717),(.216,sg*.403,.685-i*.025)],.013,hot if i==1 else black)
            for j in range(3):C('Harness ferrule',(y+.004,sg*.438,.863+j*.096),.015,.009,brass if i==1 else nickel,'Z')
        for zz in (.864,1.054):B('Loom staple',(.103,sg*.45,zz),(.089,.007,.012),iron,.004)
        for zz in (.028,.655,1.263,1.561):
            B('Corner casting',(.109,sg*.378,zz),(.137,.029,.019),iron,.005)
            bolt(-.029,sg*.377,zz,.009)
        for zz in (.032,.098,.503,.704,1.24,1.549):bolt(-.010,sg*.339,zz,.007)
    # Dark, individually lipped cooling fins and a raised high-voltage insignia.
    B('Foot plinth',(.122,0,.027),(.155,.405,.026),iron,.01)
    B('Heat exchanger flange',(.019,0,.298),(.014,.307,.219),body,.011)
    B('Intake shadow',(.001,0,.298),(.006,.284,.194),black,.006)
    for i in range(13):
        B('Louvred intake',(-.007,0,.132+i*.028),(.011,.276,.006),iron,.0025).rotation_quaternion=Q((0,1,0),-.35)
    for s in (-1,1):
        B('Intake brace',(-.019,s*.16,.3),(.005,.012,.191),body,.002)
        for z in (.105,.49):bolt(.004,s*.286,z,.0075)
    B('Dielectric barrier',(.021,0,.64),(.014,.308,.103),body,.006)
    B('Warning enamel',(.003,0,.64),(.005,.101,.086),iron,.004)
    for a,b in [((0,.709),(-.075,.58)),((-.075,.58),(.075,.58)),((.075,.58),(0,.709))]:
        strip('High tension',-.003,a,b,.005,oxide)
    for a,b in [((-.01,.668),(.015,.629)),((.015,.629),(-.013,.635)),((-.013,.635),(.008,.6))]:
        strip('Lightning flash',-.004,a,b,.006,oxide)
    for sg in (-1,1):
        for n in range(7):
            y=sg*(.132+n*.023)
            strip('Hazard bands',.004,(y-.009,.612),(y+.009,.666),.006,iron if n%2 else oxide,.003)
        for dz in (-.07,.07):bolt(.006,sg*.283,.64+dz,.007)
    # Twin mechanical meters. Pointer deflection is a visual response to the true interlock.
    glazing=f.material('Laminated inspection glass',(.42,.58,.75),.4,.108)
    tr=glazing.node_tree;pr=tr.nodes.get('Principled BSDF');clear=tr.nodes.new('ShaderNodeBsdfTransparent');mix=tr.nodes.new('ShaderNodeMixShader');mix.inputs[0].default_value=.068
    tr.links.new(clear.outputs[0],mix.inputs[1]);tr.links.new(pr.outputs[0],mix.inputs[2]);tr.links.new(mix.outputs[0],tr.nodes.get('Material Output').inputs[0])
    needles=[]
    B('Upper weather hood',(.092,0,1.597),(.155,.378,.016),iron,.008)
    B('Rubber drip edge',(-.055,0,1.583),(.008,.355,.013),black,.003)
    B('Meter tray',(.012,0,1.411),(.018,.319,.159),body,.008)
    B('Meter seal',(-.01,0,1.41),(.006,.298,.136),black,.005)
    B('Instrument facia',(-.017,0,1.41),(.004,.292,.129),iron,.003)
    for s in (-1,1):
        y=s*.182;z=1.419
        for x,rad,h,m in [(-.028,.101,.009,black),(-.037,.096,.008,nickel),(-.045,.089,.005,iron),(-.050,.082,.003,brass),(-.054,.079,.002,bone)]:
            C('Meter bezel',(x,y,z),rad,h,m)
        for j in range(29):
            ang=-1.83+3.66*j/28
            def mark(r):return (y+sin(ang)*r,z+cos(ang)*r)
            strip('Calibrated division',-.0564,mark(.057 if j%4==0 else .064),mark(.070),.0014 if j%4==0 else .00065,red if j<5 else black,.00028)
        # Painted units are geometric strokes on the porcelain dial.
        b=z-.033;tip=.011 if s<0 else -.011
        for t in (-1,1):
            strip('Meter units',-.0567,(y+.008*t,b-tip),(y,b+tip),.00135,iron,.00025)
            strip('Scale',-.0567,(y+.019*t,b),(y+.039*t,b),.00047,black,.00026)
        if s<0:strip('Crossbar',-.0567,(y-.005,b-.003),(y+.005,b-.003),.0011,iron,.00025)
        for j in range(57):
            ang=-1.83+3.66*j/56
            strip('Dial arch',-.0566,mark(.072),mark(.073),.00256,black,.00015)
        for t in (-1,1):bolt(-.0567,y+t*.032,z-.016,.0026,brass)
        needle=B('Damped pointer',(0,0,.031),(.0013,.00165,.039),red,.0007)
        pivot=f.obj('Meter pivot',None);pivot.location=A+V((-.059,y,z));needle.parent=pivot;needle.location=(0,0,.031);needles.append(pivot)
        B('Pointer counterbalance',(0,0,-.011),(.0015,.0033,.008),black,.0008,pivot)
        for k in range(9):
            a0=-1.83+3.66*k/8
            text=bpy.data.curves.new('Transfer print','FONT');text.body=str((8-k)*(30 if s==1 else 5))
            text.align_x='CENTER';text.align_y='CENTER';text.size=.010
            text.materials.append(black if k>1 else red)
            letter=f.obj('Meter scale',text);letter.location=A+V((-.0567,y+sin(a0)*.0485,z+cos(a0)*.0485))
            letter.rotation_euler=(pi/2,0,-pi/2)
        C('Inspection lens',(-.068,y,z),.0798,.00085,glazing,r=.0003)
        C('Pointer nut',(-.062,y,z),.011,.003,iron)
        C('Pointer axle',(-.065,y,z),.005,.002,brass)
        for i in (-1,1):bolt(-.023,s*.281,1.409+i*.114)
    for k in range(4):
        z=1.33+k*.051
        B('Relay seal',(-.022,0,z),(.009,.073,.022),black,.003)
        B('Tell-tale',(-.032,0,z),(.003,.064,.016),smoke,.002)
        for j in range(8):
            B('Refracting lens',(-.036,.014*(j-3.5),z),(.0015,.0052,.009),pulse,.0012)
    # A deep cavity, porcelain standoffs, actual cable routing, solder lugs.
    for sg in (-1,1):
        y=sg*.25
        B('Junction enclosure',(.143,y,.998),(.056,.072,.168),iron,.008)
        B('Terminal block',(.084,y,1.),(.006,.063,.152),black,.004)
        for j in range(3):
            yy=y+.036*(j-1)
            B('Busbar',(.067,yy,1.01),(.005,.009,.107),hot,.0025)
            for dz in (-.083,.083):
                z=1.01+dz
                C('Bushing',(.06,yy,z),.015,.014,bone)
                C('Copper washer',(.045,yy,z),.012,.002,hot)
                bolt(.042,yy,z,.007,brass)
                for i in range(4):C('Ceramic fin',(.051+i*.007,yy,z),.017,.0015,bone)
            for i in range(9):
                C('Braided sleeve',(.066,yy,.974+i*.0075),.0115,.0028,hot if j==1 else nickel,'Z',r=.001)
            for dz in (-1,1):
                zz=1.01+dz*.099
                f.wire('Jumper',[(.066,yy,zz),(.052,yy,zz+dz*.027),(.028,yy+sg*.021,zz+dz*.049),(.025,yy+sg*.031,zz+dz*.074)],.0065,[black,oxide,iron][j])
        B('Flange',(.018,sg*.309,1.),(.021,.019,.193),iron,.004)
        for zz in (.852,.941,1.032,1.15):bolt(-.004,sg*.307,zz,.007)
        B('Recess reveal',(.0,sg*.302,1.),(.004,.003,.148),brass,.001)
        for j in range(12):B('Vented cheek',(.026,sg*.278,.943+j*.011),(.008,.011,.0024),iron,.001)
    for z in (.791,1.211):
        B('Gasket band',(.009,0,z),(.013,.326,.021),iron,.004)
        B('Chamfered sill',(-.004,0,z),(.004,.264,.008),nickel,.002)
        for y in (-.305,.305):bolt(-.004,y,z,.007)
    # Functional hinge sleeves and pivot bosses. Only parented parts move.
    for q,y0,L,rad in [('cab_hinge',-.03,.173,.017),('cab_axle',0,.119,.022)]:
        z=1.17 if y0 else .851;x=.012 if y0 else .103
        for j in range(9):
            y=y0+L*(j-4)/4.5
            C('Trunnion bearing',(x,y,z),rad+.001*(j%2),L/9-.001,brass if j%3==1 else iron,'Y')
            C('Pivot band',(x,y-L/9,z),rad+.0007,.001,nickel,'Y')
        for sign in (-1,1):
            y=y0+(L+.007)*sign
            C('End cap',(x,y,z),rad*1.28,.008,nickel,'Y')
            B('Metal clevis',(x+.014,y,z),(.021,.012,.023),iron,.005)
            bolt(x-.008,y,z,.007,brass)
    # Raised metal flanges outside the actual contact patch. The grip centre remains flush.
    plate=p['cab_door']
    for s in (-1,1):
        B('Locking channel',(-.0086,s*.147,0),(.0025,.007,.068),nickel,.0015,plate)
        for z in (-.058,.045):bolt(-.012,s*.146,z,.004,brass,plate)
    B('Hatch light seal',(-.009,0,.038),(.001,.132,.009),black,.0008,plate)
    for j in range(16):B('Hatch register',(-.0105,-.119+j*.0158,.038),(.0005,.005,.0035),nickel if j%4==0 else iron,.00035,plate)
    for pkey,L,sz,mat in [('cab_door_pad',.14,.047,oxide),('cab_lever_pad',.104,.038,red)]:
        pad=p[pkey];dep=.004 if pkey=='cab_door_pad' else .009
        for s in (-1,1):
            B('Protective return',(-dep+.00045,0,s*(sz-.004)),(.0007,L-.003,.0028),iron,.00057,pad)
            B('Bevel reveal',(-dep+.00015,0,s*(sz-.0085)),(.00014,L-.012,.00083),brass if mat==oxide else nickel,.0002,pad)
            for j in range(2):
                t=.012*j
                for v in (-1,1):strip('Embossed direction',-dep,(s*(L-.02-t),.013*v),(s*(L-.029-t),0),.0021,black,.00016,pad)
            for zz in (-1,1):
                C('Button fastener',(-dep,s*(L-.01),zz*(sz-.015)),.0035,.0002,nickel,parent=pad,r=.00016)
                C('Recess',(-dep-.0002,s*(L-.01),zz*(sz-.015)),.0017,.0001,black,parent=pad,r=.00007)
        half=L-.048
        B('Traction strip',(-dep+.00008,0,0),(.00013,half,sz*.49),iron,.00009,pad)
        for i in range(-13,14):
            B('Ribbed elastomer',(-dep-.00006,half*i/14,0),(.000085,half/34,sz*.43),black,.000075,pad)
    for j in range(2):
        B('Breaker yoke',(-.001,(-1 if j else 1)*.063,0),(.008,.012,.048),brass,.0025,p['cab_stem'])
    # Inner service reflection and narrow strip light; no artificial power before the interlock.
    l=f.light('Vault skylight',(-.24,-.26,1.263),(.065,0,.971),(.57,.79,1.),1.68,.21)
    l.shape='RECTANGLE';l.size=.295;l.size_y=.086
    l=f.light('Cabinet edge',(-.18,.329,1.146),(.12,.07,.902),(1.,.71,.422),1.38,.24)
    l.shape='RECTANGLE';l.size=.21;l.size_y=.048
    led=f.light('Contactor illumination',(.013,.024,1.16),(.10,0,.934),(1.,.55,.25),0.,.18)
    def animate(i,on,bake):
        t=(i-f.META['power_frame'])/25 if on else -1
        for n,o in enumerate(needles):
            v=max(0.,t-.48-.083*n);a=1-math.exp(-5.6*v)*(math.cos(9*v)+.62222*math.sin(9*v))
            o.rotation_euler.x=-1.7+(2.67-.37*n)*a
            if bake:o.keyframe_insert('rotation_euler',frame=i+1)
        led.energy=1.46*min(max(t*7,0),1)
        if bake:led.keyframe_insert('energy',frame=i+1)
    # Match the lower fascia to the 23 mm factory recess. Keep the approach volume clear.
    for ob in f.GROUP.objects:
        if ob.name.startswith(('Dielectric barrier','Warning enamel','Hazard bands','Lightning flash','High tension')) or (ob.name.startswith(('Bolt seat','Shouldered cap','Socket recess')) and .55<ob.location.z-A.z<.74 and abs(ob.location.y-A.y)<.30):
            ob.location.x+=.0265
        if ob.name.startswith(('Gasket band','Chamfered sill')) and ob.location.z-A.z<1.:
            ob.location.x+=.034
    p['cab_sill'].data.materials[0]=iron
    return animate
