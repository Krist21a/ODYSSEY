"""Overlook matte in real geometry. Curvature radius matches the atlas. No simulated walking."""
from kit import *
from earth import planet
s.name='ASTERIA   /   The long window'
rng=random.Random(2075);rnd=rng.uniform;pick=rng.choice
stone=mat('Silica',(.487,.527,.54),.38,.32)
chalk=mat('Ceramic',(.764,.743,.67),.31,.39)
ti=mat('Titanium',(.183,.21,.25),.66,.31)
iron=mat('Oxide steel',(.079,.105,.129),.81,.34)
night=mat('Carbon',(.019,.024,.032),.46,.36)
asphalt=mat('Basalt',(.07,.092,.121),.24,.4)
onyx=mat('Insulation',(.009,.013,.018),.21,.32)
copper=mat('Copper',(.367,.158,.028),.65,.29)
ochre=mat('Ochre',(.982,.422,.098),.24,.395)
glass=mat('Curtain wall',(.028,.074,.096),.52,.147)
foil=mat('Solar cell',(.011,.039,.079),.73,.169)
ice=mat('Beacon',(.256,.629,1),em=6.2)
blue=mat('Lighting',(.129,.496,1),em=2.8)
warm=mat('Sunrise',(1,.551,.243),em=4.3)
yellow=mat('Amber',(1,.325,.057),em=7.41)
white=mat('Neutral',(.62,.842,1),em=3.9)
red=mat('Warning',(.991,.035,.01),em=17.2)
# Use the original G1 at (0,58) looking along +Y. This is a posed architecture shot.
with bpy.data.libraries.load(str(ROOT/'blender/Sector.blend'),link=False) as (all_data,loaded):
    loaded.collections=[c for c in all_data.collections if c.startswith('00    /') or c.startswith('04    /')]
for group in loaded.collections:
    if group is None:continue
    s.collection.children.link(group)
    if group.name.startswith('00'):
        for ob in group.objects:
            q=Quaternion(Z,pi/2);ob.rotation_quaternion=q@ob.rotation_quaternion
            ob.location=q@(ob.location+V((60,0,-.034)))+V((0,58,0))
    else:
        for ob in group.objects:
            if ob.name.startswith('Hull'):ob.hide_render=True;ob.hide_viewport=True
# Tall panoramic structural glazing. The window above the rail remains optically clear.
b=Batch('05    /   Gallery','Handrail',.017)
for height,width,thick,m in [(.026,.81,.62,iron),(.234,.23,.711,ti),(.381,.076,.702,asphalt),(.427,.041,.771,stone),(.119,.051,.794,ice),(.893,.128,.225,iron),(.971,.041,.206,stone),(.797,.029,.142,ti)]:
    b.box((0,64.758,height),(52,thick,width),m)
for i in range(-8,9):
    x=3.112*i+1.52
    b.box((x,64.795,.56),(.149,.311,.822),iron)
    b.box((x,64.62,.571),(.107,.101,.41),ti)
    b.box((x,64.375,.245),(.292,.153,.335),asphalt)
    b.box((x,64.284,.242),(.126,.06,.073),yellow)
    b.box((x,64.424,.287),(2.916,.073,.119),night)
    b.box((x,64.364,.24),(1.912,.085,.033),white)
for i in [-2,-1,0,1,2]:
    x=i*12.5-7.8
    b.box((x,64.94,5.17),(.314,.694,10.34),iron)
    b.box((x,64.552,5.17),(.231,.123,10.34),ti)
    for q in [-1,1]:
        b.box((x+q*.189,65.05,5.17),(.063,.45,10.34),stone)
        b.beam((x+q*.1,64.985,6.13),(x+q*3.66,64.985,9.31),.25,.346,iron)
    b.box((x,64.631,1.9),(.529,.56,3.67),iron)
    b.box((x,64.329,2.13),(.128,.092,2.91),white)
    b.box((x,64.402,1.07),(.65,.57,.53),ti)
    b.beam((x,64.68,4.902),(x,60.85,9.32),.826,.944,night)
    b.beam((x,64.31,4.715),(x,60.55,9.27),.604,.43,ti)
    b.beam((x,64.052,4.731),(x,60.25,9.19),.123,.097,white)
for q in [-1,1]:
    b.box((q*25,58,4.45),(1.07,15,9.1),ti)
b.box((0,50.9,4.57),(50,.49,9.21),asphalt)
b.box((0,57.7,9.47),(52,15,.726),night)
b.box((0,64.83,9.248),(53,.947,.523),stone)
b.box((0,64.739,8.813),(52,.436,.526),ti)
for i in range(-13,14):b.box((2*i,64.678,8.497),(1.81,.151,.112),white)
for y,w,m in [(63.88,.059,stone),(63.66,.064,asphalt),(63.2,.421,iron),(63.034,.05,stone),(61.617,.064,ti),(56.47,.33,night)]:
    b.box((0,y,.012),(48,w,.019),m)
for j in range(-26,27):
    x=j*.783
    b.box((x,63.21,.027),(.689,.223,.022),white if j%5 else night)
    for q in [-1,1]:b.box((x,63.631+q*.066,.024),(.37,.042,.021),ochre if j%4==0 else ti)
b.flush()
for vtx in next(ob for ob in collection('05    /   Gallery').objects if ob.name=='Handrail').data.vertices:
    p=vtx.co
    if p.z>5:p.z=5+(p.z-5)*1.85
def U(a):return V((0,-sin(a),cos(a)))
def T(a):return V((0,cos(a),sin(a)))
def point(x,a,h):return V((x,0,1500))-U(a)*(1500-h)
def tower(b,x,a,z,w,d,h,m):
    b.box(point(x,a,z),(w,d,h),m,(X,T(a),U(a)))
def rib(b,x,a0,a1,z,w,d,m,count=160):
    for i in range(count):
        a=a0+(a1-a0)*(i+.5)/count
        tower(b,x,a,z,w,2*(1500-z)*math.tan((a1-a0)/count*.5)+.21,d,m)
b=Batch('06    /   City','Inner ring')
rib(b,0,.045,3.25,-30,424,58,asphalt)
b.flush()
# Concourse, service shafts, utility pipes and rail lead-ins.
b=Batch('06    /   City','Maintenance promenade')
for q in [-1,1]:
    for x,z,w,h,m in [(6,-.15,5,2.3,night),(12.4,.63,3.7,3.12,iron),(6.1,1.11,.23,.21,white),(13,2.3,.45,.43,stone),(15.78,.67,.835,1,ti),(17.1,1.4,.236,.38,warm),(20.2,.052,2,1.61,iron),(27,.023,3,.76,glass),(32.2,.331,.455,.13,ti),(42,1,6,3,iron),(44.3,2.57,.85,.4,stone),(82,.2,2.54,1.1,ice)]:
        rib(b,q*x,.084 if x<19 else .066,.176,z,w,h,m,34)
    for x,z,w,h,m in [(4,-.45,.31,.6,white),(4.71,-.66,.67,.61,ti),(2.2,-.64,.119,.64,warm),(5.18,.083,.35,.41,blue),(10,1.41,1.67,.49,stone),(15,1.16,1.4,.316,white)]:
        rib(b,q*x,.061,.227,z,w,h,m,60)
    for j in range(12):
        a=.054+j*.011
        for k in range(7):
            x=q*(49+k*18);h=rnd(1,7.5)+(j*1.02 if k%3 else 0)
            tower(b,x,a,h*.5-1,16.78,13.1,h+1.14,pick([ti,iron,glass,asphalt,night]))
            tower(b,x,a,h,13.5,11.16,1.54,ti)
            tower(b,x,a,h+.74,11.46,9,.84,pick([glass,iron,glass,stone]))
            tower(b,x,a-.00431,h-.55,11,1.67,.691,pick([warm,white,blue,glass]))
            if k==1 and j%3==1:
                tower(b,x,a,9,1.73,3.73,18,ti)
                tower(b,x,a,18,1.56,2.73,.74,red)
        tower(b,q*11.3,a,.54,9,11.43,1.72,ti)
        tower(b,q*11.3,a,1.46,8.81,9.24,.571,night)
        tower(b,q*11.3,a-.003755,1.05,8.36,.43,.36,warm if j%3==0 else white)
        for f in range(7):tower(b,q*(7.9+f),a-.00393,.08,.46,.51,1.38,stone)
        tower(b,q*22,a,.16,25.6,2,.79,ti)
        tower(b,q*39,a,1.28,7.35,8.4,2.36,ti)
        tower(b,q*39,a-.00287,1.93,6.33,.63,.36,white if j%2 else warm)
        for k in range(5):
            tower(b,q*(24+k*2.6),a,.55,.68,16.54,.56,stone)
    for j in range(14):
        tower(b,q*12.62,.16+j*.032,7.31,14,3.41,1.07,night)
    tower(b,q*12.62,.158,5.21,14.61,3.41,3.27,ti)
    tower(b,q*12.62,.1568,5.21,11.17,1.75,1.08,white)
b.flush()
b=Batch('06    /   City','Inner ring trim')
for q in [-1,1]:
    for x,z,w,h,m in [(208,1,15,54,iron),(207,27,15,6,stone),(196,31,3,3,warm),(95,2,17,4,night),(91,3.61,1.55,1.7,blue),(13,4,18,6,iron),(7,7.2,1.61,1.25,stone),(17,8,1.13,1.5,warm)]:
        rib(b,q*x,.157 if x<35 else .113,3.19,z,w,h,m)
    for i in range(54):
        a=.109+i*.0537
        tower(b,q*205,a,17,19,16,48,ti)
        tower(b,q*205,a,53,5,7,27,iron)
        tower(b,q*205,a,67,2.4,3,3,red)
        if i%3==0 and i>1:
            tower(b,0,a,14,402,12,9,ti)
            tower(b,0,a-.0038,15,378,2,2,ice if i%12==0 else stone)
b.flush()
for zone in range(3):
    b=Batch('06    /   City','Blocks '+str(zone+1))
    for i in range(29):
        j=zone*29+i;a=.079+.0346*j
        for k,x in enumerate([-173,-137,-106,-71,-40,40,71,106,137,173]):
            if k in [2,7] and j%3!=1:continue
            if j<5:continue
            h=min(177,rng.expovariate(.024)+18)
            if j<10:h*=.54 if abs(x)>85 else .19
            if j<16 and abs(x)<101:h*=.5
            if abs(x)<55:h*=.38
            if j%7==3 and k in [1,8]:h=172
            w=rnd(20,29);d=rnd(23,46)
            material=pick([stone,stone,ti,asphalt,chalk,glass,night,ti,iron])
            tower(b,x,a,h*.5-2,w,d,h+6,material)
            tower(b,x,a,h+1,w*.792,d*.72,4,iron)
            tower(b,x,a,h+4,w*.527,d*.411,6,pick([ti,stone,glass,night]))
            tower(b,x,a,h+7.15,w*.392,d*.276,1,pick([night,warm,glass,blue,ti,ti]))
            if h>47:
                for q in [-1,1]:
                    tower(b,x+q*(w*.5-1.39),a,h*.5,2.4,d+1.85,h+2,ti if j%3 else stone)
                if j%2:
                    tower(b,x-w*.29,a,h*.59,.99,d+1.82,h*.64,pick([stone,blue,warm]))
                if h>92:
                    tower(b,x+w*.24,a,h+11,2.3,3,24,iron)
                    tower(b,x+w*.24,a,h+23,1.83,2,2,red)
            stories=max(2,int(h/6.15))
            for n in range(stories):
                z=h-(n+.64)*h/stories
                distance=-.5*d/(1500-z)
                tower(b,x,a+distance,z,w*.77,1.9,3.06,glass if material!=glass else ti)
                if rng.random()>.68:continue
                lamp=pick([warm,warm,ice,white,blue,yellow])
                tower(b,x+rnd(-.124,.124)*w,a+distance-.00068,z,w*rnd(.144,.51),.66,rnd(.8,1.84),lamp)
                if n%3==1:
                    tower(b,x,a,z-1.6,w+.774,d+.733,.865,ti)
                if h>74:
                    tower(b,x+(-1 if x>0 else 1)*w*.5,a,z,1.27,d*.66,1.47,lamp if n%3==0 else glass)
    b.flush()
b=Batch('07    /   Core','Spoke elevators and the central axle')
b.tube((-1980,0,1500),(6200,0,1500),95,iron,72)
b.tube((-256,0,1500),(256,0,1500),233,ti,72)
for a in [1.188,2.085,2.982]:
    tower(b,0,a,677,57,51,1275,iron)
    for q in (-1,1):
        tower(b,q*39,a,717,12,44,1294,stone)
        tower(b,q*46,a,725,4,33,1287,ti)
        tower(b,q*39,a-.036,685,4,4,1147,white)
        b.tube(point(q*164,a+q*.046,0),point(q*61,a,1307),7,ti)
        for j in range(16):
            b.beam(point(q*(143-j*5),a,65+j*76),point(q*39,a,131+j*76),6,9,iron)
        for j in range(48):
            z=69+j*26
            tower(b,q*28,a-.5*54/(1500-z),z,12,4,19,pick([ti,stone,night,blue]))
    for z,r in [(31,194),(111,97),(452,75),(799,77),(1236,112)]:
        tower(b,0,a,z,r,r,46,ti)
        tower(b,0,a,z+19,r+1.1,r+1.1,3.7,warm)
        tower(b,0,a,z+31,r*.87,r*.87,17,iron)
b.flush()
# The next inhabited cylinder is seen in profile to starboard.
b=Batch('07    /   Core','Conservatory in the distance')
rib(b,2250,-.85,3.8,-45,344,145,iron)
for x,z,w,h,m in [(2076,-18,15,123,stone),(2067,-17,4,104,ti),(2064,4,4,9,warm),(2110,21,37,9,glass),(2290,29,108,15,glass)]:
    rib(b,x,-.82,3.74,z,w,h,m)
for i in range(95):
    a=-.76+i*.046
    tower(b,2063,a,-39,7,59,52,rng.choice([ti,stone,asphalt]))
    if i%2==0:tower(b,2062,a,-3,8,13,139,ti)
    if i%5==0:tower(b,2061,a,68,5,7,6,red)
for a in (0,1.04,2.08,3.12):
    tower(b,2250,a,720,89,76,1370,ti)
b.flush()
c=camera('04   /   A signal from above',(2.8,54.92,.96),(1.22,58.92,1.952),16.2)
world((.098,.152,.229),.49)
nt=s.world.node_tree;path=nt.nodes.new('ShaderNodeLightPath');mix=nt.nodes.new('ShaderNodeMixRGB')
mix.inputs[1].default_value=(.098,.152,.229,1);mix.inputs[2].default_value=(.003,.009,.024,1)
nt.links.new(path.outputs[0],mix.inputs[0]);nt.links.new(mix.outputs[0],nt.nodes['Background'].inputs[0])
planet(c,(-126000,-84600,-120000),137000)
stars=next(o for o in collection('80    /   Earth').objects if o.name.startswith('Background stars'))
for vert in stars.data.vertices:
    diff=vert.co-c.location;axis=c.rotation_euler.to_quaternion()@Z
    vert.co+=1.54*(diff-axis*diff.dot(axis))
stars.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value=1.5
light('Sun',(-6,4,4),(0,0,0),5.65,(1,.734,.482))
light('Rim',(4,3,1),(0,0,0),2.61,(.294,.59,1))
light('Exterior',(-7,64.2,5.4),(1,56,0),875,(1,.748,.557),(6,4))
light('Blue reflection',(3,55,4),(0,58,.5),177,(.446,.722,1),(3.2,2.5))
light('Lightbox',(-4,56,3.2),(0,58,1),68,(.824,.878,1),(1,2))
save('Overlook',c,2880,1620)
shoot(c,'Overlook',2880,1620,24)
