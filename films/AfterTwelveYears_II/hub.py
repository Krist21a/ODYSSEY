"""The torn terminal and the last waiting room. World distances in metres."""
import bpy, bmesh, math, random
from mathutils import Vector,Quaternion,Matrix
import fixture as fx
from fixture import box,light,emit,material,wire,ORG
V=Vector
def layer(s,name):
    fx.GROUP=bpy.data.collections.new(name);s.collection.children.link(fx.GROUP)
def architecture(s):
    rng=random.Random(1212);pi=math.pi
    layer(s,'12   /   Caldera interchange')
    iron=material('Carbon ribs',(.044,.066,.092),.64,.34,True)
    ice=material('Titanium in shade',(.24,.307,.354),.48,.42,True)
    hull=material('Enamel • salt',(.42,.49,.50),.42,.40,True)
    brass=material('Damaged safety trim',(.42,.155,.051),.67,.47,True)
    black=material('Ceramic insulator',(.009,.017,.027),.27,.44)
    phosphor,f=emit('Cold edge',(.34,.67,1.));f.default_value=1.1
    vec=[];fac=[];ind=[];mats=[iron,ice,hull,brass,black,phosphor]
    def bar(p,q,w,h,mi):
        a,b=V(p),V(q);u=(a-b).normalized();v=u.cross(V((0,1,0)))
        if v.length<.001:v=u.cross(V((0,0,1)))
        v.normalize();l=u.cross(v)*h;v*=w;n=len(vec)
        vec.extend(t+v*i+l*j for t in (a,b) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)])
        for face in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:fac.append(tuple(n+x for x in face));ind.append(mi)
    def flush(name):
        me=bpy.data.meshes.new(name);me.from_pydata(vec,[],fac)
        for m in mats:me.materials.append(m)
        me.polygons.foreach_set('material_index',ind);fx.obj(name,me);vec.clear();fac.clear();ind.clear()
    def polar(t,r=30,d=0):
        x=r*math.cos(t);z=r*math.sin(t)
        return V((-23+x*.91+.33*d,97+x*.33-.945*d,20+z*.95))
    for j in range(176):
        if 59<=j<75 or 122<=j<126:continue
        a=j*pi/88;b=a+pi/88
        for d in (-2,2):
            for k,r in enumerate([27,27.7,29.85,31,31.45]):
                rad=(.16,.24,.90,.08,.05)[k]
                bar(polar(a,r,d),polar(b,r,d),rad,.18 if k!=2 else .84,[2,1,0,2,2][k])
            bar(polar(a,27.8,d),polar(b,29.5,d),.10,.24,1)
            bar(polar(a,30.4,d+.91),polar(b-.001,30.4,d+.91),.21,.12,2 if j%9 else 3)
            if j%2:bar(polar(a,28.9,d+.42),polar(b-.008,28.9,d+.42),.048,.04,5)
        for r in (27.3,30.2):bar(polar(a,r,-2),polar(a,r,2),.12,.13,1)
        if j%8==2:
            for h in range(4):
                r=27.3+h*1.25;bar(polar(a,r,-3),polar(a,r,3.2),.39,.35,2)
            bar(polar(a,26.7,3.3),polar(a,32,3.3),.38,.24,1)
            for h in range(3):bar(polar(a+.005*h,26.8,3.61),polar(a+.005*h,31.3,3.61),.027,.09,3)
    for j in [3,12,25,44,56,79,86]:
        p=polar(j*pi/88,31.25);q=p+V((20,33,90))
        for dx in [-.45,0,.45]:bar(p+V((dx,0,0)),q+V((dx,0,0)),.10,.10,1)
    for j in range(20):
        p=polar(59*pi/88,rng.uniform(27,31),rng.uniform(-2,2))
        for k in range(6):
            q=p+V((rng.uniform(-.5,.03),rng.uniform(-.2,.2),rng.uniform(-2.45,-.45)))
            bar(p,q,.035,.035,0);p=q
    flush('Fractured wheel   /   63 m')
    for j in range(54):
        x=rng.uniform(-135,165);y=rng.uniform(120,211);w=rng.uniform(2.,7.6)
        h=rng.uniform(17,58)+abs(x)*.08
        if -58<x<8:h+=23
        bar((x,y,h+3),(x,y,128),w*.72,w*.72,0)
        for k in range(16):
            a=k*pi/8;b=(k+1)*pi/8
            def circle(t,z,r=1.):return (x+w*r*math.sin(t),y+w*r*math.cos(t),h+z)
            bar(circle(a,0,.62),circle(a,10),.30,.23,1)
            bar(circle(a,10),circle(a,95),.26,.25,2 if k%3 else 1)
            for z in (10,11.5,16,25,26,36,49,50,53):
                bar(circle(a,z),circle(b,z),.34,.52,1 if z%2 else 2)
            if k%4:bar(circle(a,8,.91),circle(b,8,.91),.045,.09,5)
        for k in range(12):
            r=rng.uniform(.1,.6);p=circle(k*pi/6,2,r);bar(p,(p[0],p[1],h-rng.uniform(2,14)),.058,.068,1)
    flush('Inverted passenger spires   /   pylons and lifts')
    layer(s,'13   /   Empty platforms')
    def block(n,p,sz,m,be=.002):return box(n,ORG+V(p),sz,m,be)
    for x in [2.47,6.81]:
        block('Platform lintel',(x,2.66,4.24),(2.168,.155,.132),iron,.03)
        block('Bronze soffit',(x,2.54,4.12),(2.155,.015,.025),brass)
    for x in (-8.85,6.6):
        for dx in (-.19,.19):block('Canopy column',(x+dx,2.75,2.17),(.078,.14,2.17),ice,.02)
        for z in (.16,1.1,3.6,4.06):block('Rib',(x,2.75,z),(.32,.18,.092),iron,.015)
    for i in range(7,12):
        x=-8.2+i*1.32
        if i in (3,6,7):continue
        block('Broken canopy slat',(x,2.16,4.35),(.635,.76,.026),ice,.009)
    for j in range(6):
        x=-7.56+j*.079
        wire('Severed loom',[(x,2.55,4.21),(x,2.41,3.66),(x+.14,2.39,2.63),(x+.27,2.4,1.08+rng.uniform(-.5,1.))],.016,black)
    for j in range(68):
        x=-8+j*.20
        block('Drain grate',(x,-.620,.0007),(.088,.05,.00065),iron,.0005)
        for y in [-.642,-.6]:block('Recess',(x,y,.0018),(.071,.006,.00025),black,.0001)
    for i in range(2):
        block('Bronze inlay',(-1.21,-.716-.023*i,.001),(6.86,.004,.0004),brass,.0003)
    for x in (1.,1.45):
        block('Unclaimed luggage',(x,1.18,.31),(.185,.146,.303),brass if x==1 else iron,.045)
        for k in [-1,1]:block('Luggage band',(x+k*.123,1.18,.31),(.012,.149,.303),black,.008)
        block('Handle',(x,1.18,.651),(.091,.022,.028),black,.018)
    rail=[]
    for i in range(6):
        x=.62+i*.97
        mat,strength=emit('Low platform guide %d'%i,(1.,.52,.18))
        block('Side lamp',(x,.68,.006),(.45,.028,.005),mat,.004)
        block('Luminaire',(x,2.48,4.037),(.464,.064,.025),mat,.007)
        l=light('Reading pool',(x,1.34,2.95),(x,1.86,0),(1.,.48,.19),0.,1.22)
        rail.append((strength,l))
    # Relocate the intact passenger bench and scarf from the old concourse into this bay.
    seats=next(c for c in bpy.data.collections if c.name.startswith('05 '))
    for ob in seats.objects:
        ob.location+=V((-.57,4.99,0))
    for n in ['Last light on scarf','Seat glint']:bpy.data.objects[n].location.y+=4.99
    for ob in s.objects:
        if ob.type=='LIGHT' and ob.name in ['December sun','Sky vault','Near bounce','Earthshine']:ob.data.energy*=.66
    light('Track bounce',(-5.6,1.,1.7),(-5.3,.0,.15),(.43,.58,1.),68.,2.)
    port=bpy.data.objects['Pressure window | reveal'];port.scale.x*=1.47;port.scale.z*=1.46
    light('Reflected bookend',(-3.7,-1.8,3.75),(-4.3,0.,.8),(.62,.71,1.),134.,2.)
    return rail
