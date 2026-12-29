"""ASTERIA orbital master study. The axle runs along X. Rotation rings share a 1500 m reference radius."""
from kit import *
from earth import planet
s.name='ASTERIA   •   2087   /   orbital plan'
rng=random.Random(2075)
rnd=rng.uniform;pick=rng.choice
chalk=mat('Beta cloth',(.716,.747,.74),.26,.385)
hull=mat('Ceramic tiles',(.438,.478,.50),.49,.314)
titan=mat('Titanium',(.248,.282,.31),.81,.29)
iron=mat('Steel',(.093,.12,.148),.8,.28)
black=mat('Anodized',(.016,.022,.031),.57,.341)
brass=mat('Metalized film',(.628,.272,.069),.76,.325)
copper=mat('Rescue markings',(.787,.192,.047),.44,.385)
solar=mat('Solar wafers',(.016,.037,.098),.51,.22)
glass=mat('Observation windows',(.049,.145,.187),.6,.13)
land=mat('Hydroponics',(.065,.139,.083),.16,.56)
ice=mat('Cool markers',(.396,.726,1),.08,.19,6.2)
warm=mat('Habitation lights',(1,.54,.191),.12,.24,5.7)
red=mat('Navigation',(.99,.065,.009),.13,.21,12)
guide=mat('Rail power',(.22,.51,.78),.45,.22,1.55)
world((.084,.152,.282),.255)
D=lambda a:V((0,sin(a),cos(a)))
T=lambda a:V((0,cos(a),-sin(a)))
def pt(x,r,a):return X*x+D(a)*r
def cub(b,x,r,a,l,w,h,m):
    b.box(pt(x,r,a),(l,w,h),m,(X,T(a),D(a)))
def rim(b,x,r,depth,th,m,n=216):
    for j in range(n):
        a=tau*j/n
        cub(b,x,r,a,depth,2*(r+th*.48)*math.tan(pi/n)+.16,th,m)
rings=[(-2250,424,0),(0,334,.22),(2260,373,.46)]
for rid,(cx,width,phase) in enumerate(rings):
    group=['01    /   Habitat    •    1500 m','02    /   Conservatory','03    /   Foundry'][rid]
    inner=1500
    b=Batch(group,'Radial bearing / spokes')
    for r,l,clr in [(198,width*1.43,iron),(230,width*.86,hull),(244,width*.69,black),(249,70,titan)]:
        b.tube((cx-l/2,0,0),(cx+l/2,0,0),r,clr,64)
    for k in [-1,1]:
        for d,r,w,m in [(.42,239,16,brass),(.47,217,20,chalk),(.56,205,9,ice),(.69,206,13,titan)]:
            a=cx+width*d*k
            b.tube((a-w*.5,0,0),(a+w*.5,0,0),r,m,72)
    count=[7,6,8][rid]
    for n in range(count):
        a=tau*n/count+phase
        cub(b,cx,858,a,66,48,1290,iron)
        cub(b,cx,842,a,50,60,1290,titan)
        for q in (-1,1):
            cub(b,cx+q*34,861,a,7,38,1260,hull)
            cub(b,cx+q*38,861,a,2,5,1240,guide)
            b.tube(pt(cx+q*54,196,a),pt(cx+q*103,1498,a),6.4,chalk)
            b.tube(pt(cx+q*14,232,a),pt(cx+q*156,1510,a+.085*q),5.1,titan)
            for j in range(14):
                r1=250+86*j
                b.beam(pt(cx+q*(29 if j%2 else 56+.035*r1),r1,a),pt(cx+q*(29 if not j%2 else 56+.035*(r1+86)),r1+86,a),5,7,iron)
        for d,w,r,clr in [(310,132,140,hull),(413,86,40,iron),(963,108,69,titan),(1395,183,200,iron),(1462,247,74,chalk)]:
            cub(b,cx,d,a,w,w*.83,r,clr)
        for j in range(12):
            cub(b,cx,458+j*80,a,81,63,6,pick([iron,black,brass]))
        cub(b,cx-43,rnd(505,1320),a,27,31,71,chalk)
    b.flush()
    b=Batch(group,'Sandwich hull / ring rails')
    rim(b,cx,1552,width,103,iron)
    rim(b,cx,1534,width*.98,72,black)
    rim(b,cx,1510,width*.85,26,titan)
    rim(b,cx,1591,width*.71,42,black)
    for q in [-1,1]:
        for shift,r,dp,h,m in [(.45,1555,31,141,hull),(.50,1578,16,21,black),(.502,1512,13,25,iron),(.45,1626,34,16,titan),(.42,1490,52,16,hull),(.33,1612,12,14,brass),(.24,1621,9,21,iron)]:
            rim(b,cx+q*width*shift,r,dp,h,m)
    b.flush()
    b=Batch(group,'Panel grid / outer piers')
    for j in range(120):
        a=tau*j/120+phase
        for q in (-1,1):
            x=cx+q*(width*.5+2)
            cub(b,x,1546,a,10,75,87,black)
            cub(b,x+q*7,1554,a,11,71,56,pick([chalk,hull,hull,titan]))
            cub(b,x+q*11,1522,a,9,65,9,titan)
            cub(b,x+q*12,1523,a,9,47,3,pick([warm,ice,guide,black]))
            for k in (0,1,2):
                cub(b,x+q*14,1542+k*17,a+.008,3,29,11 if k==2 else 6,pick([hull,titan,iron,black]))
            if j%5==0:
                cub(b,x+q*12,1546,a,21,21,157,iron)
                cub(b,x+q*21,1546,a,10,14,145,copper if j%15==0 else chalk)
                cub(b,x+q*27,1496,a,4,14,8,red)
            x=cx+q*width*.38
            cub(b,x,1619,a,42,70,13,pick([chalk,titan,hull,iron]))
            cub(b,x,1484,a,28,74,17,glass)
            cub(b,x,1474,a,6,69,5,pick([guide,ice,warm,black]))
        for k in range(5):
            x=cx+width*(k-2)*.13
            dp=rnd(5,19)
            cub(b,x,1612+dp*.43,a,width*.125,72,dp,pick([hull,iron,iron,titan,black]))
            if j%8==1:cub(b,x,1629,a,width*.126,16,12,copper)
        if j%10==0:
            cub(b,cx,1636,a,width*.74,32,25,hull)
            for q in (-1,1):
                cub(b,cx+q*width*.3,1661,a,34,36,53,titan)
                cub(b,cx+q*width*.3,1696,a,7,7,29,iron)
                cub(b,cx+q*width*.3,1713,a,5,5,6,red)
    b.flush()
    b=Batch(group,'Inner terraces / city')
    for j in range(180):
        a=tau*j/180+phase
        for k in range(8):
            x=cx+(k-3.5)*width*.094
            if k==4:
                cub(b,x,1490,a,24,55,18,glass)
                cub(b,x,1480,a,6,55,4,guide)
                continue
            if rid==1:
                h=rnd(6,26);m=pick([glass,land,glass])
            else:
                h=min(152,12+rng.expovariate(.038 if rid==0 else .025));m=pick([chalk,hull,iron,titan,black,hull])
            cub(b,x,1497-h*.5,a,width*.085,rnd(24,51),h+4,m)
            if h>39 or rid==1:
                cub(b,x,1492-h,a,width*.073,26,6,pick([black,land,titan,ice if j%18==0 else glass]))
                if h>75:cub(b,x-width*.044,1502-h,a,3.2,21,3,pick([warm,ice,hull]))
    b.flush()
    print('Wheel',rid+1,flush=True)

g='04    /   Zero-g spine'
b=Batch(g,'Rail truss')
b.tube((-4000,0,0),(4000,0,0),86,iron,48)
for i in range(8):
    a=i*pi/4
    b.tube(pt(-3900,128,a),pt(3900,128,a),8.7,hull,10)
    cub(b,0,96,a,7600,34,14,brass if i%2==0 else titan)
    for j in range(52):
        x=-3900+150*j
        b.beam(pt(x,128,a),pt(x+150,128,a+(-1)**j*pi/4),8,6,hull)
        b.beam(pt(x,128,a),pt(x,128,a+pi/4),8,6,titan)
        if j%5!=2:
            cub(b,x+75,109,a,138,54,32,pick([hull,iron,chalk,black]))
            cub(b,x+74,126,a,114,13,3,pick([glass,black,titan,guide]))
        if j%3==1:
            cub(b,x,133,a,13,25,16,ice if j%4 else warm)
for x in [-3710,-3210,-2730,-1610,-970,-540,550,1040,1620,2750,3150,3690]:
    b.tube((x-110,0,0),(x+110,0,0),146,hull,32)
    b.tube((x-46,0,0),(x+46,0,0),156,iron,32)
    for i in range(16):
        a=tau*i/16
        cub(b,x,163,a,175,49,32,pick([hull,chalk,black,titan]))
        cub(b,x,182,a,161,7,6,ice if i%5==1 else black)
        if i%2:
            b.tube(pt(x-95,199,a),pt(x+95,199,a),24,titan,16)
            for q in (-1,1):cub(b,x+q*64,207,a,13,31,40,brass)
for q in (-1,1):
    for x,r,l,m in [(3810,171,110,hull),(3880,136,42,black),(3920,149,36,brass),(3970,111,48,titan),(3998,88,4,black)]:
        b.tube((q*(x-l*.5),0,0),(q*(x+l*.5),0,0),r,m,48)
    for i in range(24):
        a=tau*i/24
        cub(b,q*3830,172,a,116,23,13,hull if i%2 else iron)
        if i%6==0:
            cub(b,q*3880,206,a,137,11,83,titan)
            cub(b,q*3955,242,a,13,10,14,red)
        cub(b,q*3998,102,a,4,19,8,ice if i%3 else brass)
b.flush()
b=Batch('05    /   Power','Radiators / solar wings')
for q in [-1,1]:
    for side in [-1,1]:
        x=q*3320
        a=(.45 if q==1 else 1.14)+(pi if side<0 else 0)
        d=D(a);t=-T(a)
        b.tube(pt(x,55,a),pt(x,1840,a),15,titan)
        for off in (-1,1):
            b.tube(pt(x+off*48,145,a),pt(x+off*48,1840,a),6,hull)
            b.tube(pt(x+off*233,96,a),pt(x+off*43,380,a),9,titan)
            for j in range(24):
                b.beam(pt(x+off*41,182+68*j,a),pt(x,250+68*j,a),8,8,iron)
            for j in range(5):
                r=489+298*j
                xc=x+off*354
                b.box(pt(xc,r,a),(603,286,6),brass,(X,d,t))
                b.box(pt(xc,r,a),(596,276,8),solar,(X,d,t))
                for j2 in range(1,12):
                    b.box(pt(xc+49.7*(j2-6),r,a),(2 if j2%3 else 4,277,10),iron if j2%3 else titan,(X,d,t))
                for j2 in range(1,5):
                    b.box(pt(xc,r+(j2-2.5)*55,a),(594,2,10),titan,(X,d,t))
                b.box(pt(xc,r-137,a),(604,6,9),chalk,(X,d,t))
                b.beam(pt(x+off*40,r,a),pt(x+off*655,r,a),9,9,black)
                b.box(pt(x,r,a),(129,46,51),hull,(X,d,t))
        cub(b,x,1850,a,108,42,32,iron)
        cub(b,x,1867,a,15,16,15,red)
b.flush()
c=camera('01  /  Earth orbit',(-9850,-13500,6500),(0,0,0),62,roll=-3)
light('Solar key',(-4,-5,8),(0,0,0),8,(1,.905,.78))
light('Atmosphere bounce',(0,-1,-4),(0,0,0),1.28,(.35,.62,1))
light('Edge',(6,5,1),(0,0,0),2.3,(.6,.78,1))
# Keep indirect reflected light and a dark sky.
tree=s.world.node_tree
bg=tree.nodes.get('Background');path=tree.nodes.new('ShaderNodeLightPath')
mix=tree.nodes.new('ShaderNodeMixRGB')
mix.inputs[1].default_value=(.084,.152,.282,1)
mix.inputs[2].default_value=(.007,.015,.033,1)
tree.links.new(path.outputs[0],mix.inputs[0]);tree.links.new(mix.outputs[0],bg.inputs[0])
planet(c,(-22000,-151000,-120000),144400)
view(c,3200,1800)
pins={'A':pt(-2460,1500,4.18),'B':pt(-2460,1560,6.06),'C':pt(0,1540,.44),'D':pt(2260,1545,5.87),'E':(1140,0,0),'F':pt(2260,1600,3.46)}
if not draft:Path('maps/station.json').write_text(json.dumps({k:project(c,p) for k,p in pins.items()}))
save('Station',c,3200,1800)
shoot(c,'Station',3200,1800,30)
