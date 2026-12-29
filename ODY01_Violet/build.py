"""ODY-01 design / three interchangeable visual packages. All dimensions in millimetres in the new plates."""
import sys, os, math
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/'blender'))
import ody
import foundry as f
from foundry import *
device()
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
styles={'A':'HALO','B':'VESPER','C':'ECLIPSE'}
ice=mat('V02 / 01   Porcelain white',(.83,.844,.91),.24,.22,211,coat=.37)
frost=mat('V02 / 02   Pearl grey',(.49,.51,.594),.61,.237,140,coat=.28)
violet=mat('V02 / 03   Ion violet',(.154,.019,.571),.54,.217,190,coat=.44)
iris=mat('V02 / 04   Ultra violet',(.233,.029,.812),.39,.205,197,coat=.42)
plum=mat('V02 / 05   Aubergine',(.061,.010,.175),.62,.249,170,coat=.38)
silk=mat('V02 / 06   Titanium',(.213,.226,.296),.91,.254,164)
basalt=mat('V02 / 07   Black oxide',(.019,.0195,.029),.64,.276,181,coat=.13)
black=mat('V02 / 08   Carbon',(.006,.0068,.012),.34,.396,223)
gloss=mat('V02 / 09   Sapphire',(.004,.0049,.012),.68,.12,coat=.68)
soft=mat('V02 / 10   Elastomer',(.007,.0072,.012),.08,.48,250)
barrel=mat('V02 / 11   Optical coating',(.014,.005,.052),.79,.084,coat=.65)
aura=mat('V02 / 12   Excitation',(.238,.003,1.0),.20,.225,light=3.35)
arc=mat('V02 / 13   Arc',(.436,.086,1),.07,.19,light=6.1)
point=mat('V02 / 14   Pin light',(.742,.50,1),.12,.17,light=8)
ink=mat('V02 / 15   White ink',(.766,.778,.87),.08,.35)
# Draw an extruded polygon with an optional swept surface.
mm=lambda p:tuple(a*.001 for a in p)
def plate(n,uv,at,d,m,p,axis='X',r=.6,q=1,sweep=None):
    v=[]
    for dz in (-d/2,d/2):
        for u,z in uv:
            l=at+dz+(sweep(u,z) if sweep else 0)
            v.append(mm((l,q*u,z) if axis=='X' else (u,q*l,z)))
    k=len(uv)
    return mesh(n,v,[tuple(reversed(range(k))),tuple(range(k,2*k))]+[(i,(i+1)%k,(i+1)%k+k,i+k) for i in range(k)],m,r/1000,p)
def shell(n,rows,m,p,r=1.4,e=.61,count=44):
    return loft(n,[mm(row) for row in rows],m,r*.001,p,exp=e,n=count)
def disk(n,x,y,z,r,d,m,p,ax='X',b=.3,N=52):
    return cyl(n,mm((x,y,z)),r*.001,d*.001,m,ax,b*.001,p,N)
def box(n,xyz,w,m,p,b=.5,rot=None):
    return block(n,mm(xyz),mm(w),m,b*.001,rot,p)
def tor(n,xyz,r,wire,m,p,axis='X',a=0,b=2*pi):
    x,y,z=xyz
    coord=lambda u:(x,y+r*cos(u),z+r*sin(u)) if axis=='X' else (x+r*cos(u),y,z+r*sin(u))
    return hose(n,[mm(coord(a+(b-a)*i/26)) for i in range(27)],wire/1000,m,p)
def graphic(n,string,xyz,height,m,p,scale=.87,spacing=1.1,orient='X'):
    o=marking(string,mm(xyz),height/1000,m,p,orient=orient,scale=scale,depth=.000064,spacing=spacing)
    o.name=n
    return o
def visorline(p,q,n,samples,m,dep,d=.88):
    # Each sample defines a vertical cross section of the luminous blade.
    v=[]; faces=[]
    for u,h,r in samples:
        x=102-.00385*u*u+dep
        for xx,zz in [(-d,-r),(0,-r),(0,r),(-d,r)]:
            v.append(mm((x+xx,q*u,h+zz)))
    for j in range(len(samples)-1):
        for n0 in range(4):
            i=j*4+n0; k=j*4+(n0+1)%4
            faces.append((i,k,k+4,i+4))
    k=len(v);faces.extend([(3,2,1,0),(k-4,k-3,k-2,k-1)])
    return mesh(n,v,faces,m,.00013,p)
def head(t,key):
    collection(key+'  /  03   VISOR   •   '+styles[key])
    p=empty('Optical carriage  /  '+key,(.002,0,.389),None,t)
    for z,r,material in [(302,56,basalt),(311,54,silk),(320,51,soft),(329,54,plum),(335,51,iris)]:
        disk('Sealed collar',0,0,z,r,9,material,t,'Z',1.1)
    # The optical carrier attaches to the torso. No neck DOF has been added.
    shell('Core',[(-65,-8,0,42,42),(-18,-6,0,81,79),(29,-7,0,82,82),(78,-12,0,60,70),(85,-23,0,40,52)],basalt,p,2)
    cap={'A':ice,'B':ice,'C':basalt}[key]
    shell('Helmet / swept crown',[(-26,-48,0,41,72),(26,-25,0,74,87),(49,-4,0,87,84),(74,-12,0,78,77),(87,-21,0,60,58),(90,-22,0,43,37)],cap,p,2.35,.68,56)
    shell('Brow base',[(-48,23,0,54,51),(-33,25,0,62,76),(11,24,0,71,87),(43,26,0,62,83),(50,20,0,59,76)],soft,p,2.1,.66)
    shell('Black glass / optical dome',[(-49,50,0,33,42),(-28,43,0,51,68),(1,38,0,61,82),(25,34,0,61,84),(44,32,0,55,79)],gloss,p,1.55,.71,64)
    shell('Jaw / undertray',[(-73,15,0,37,33),(-60,15,0,54,51),(-38,11,0,64,66),(-29,7,0,63,70)],black,p,1.6)
    plate('Service hatch / rear',[(-43,17),(-32,43),(32,43),(43,17),(35,-11),(-35,-11)],-95.25,14.5,basalt,p,r=1.6)
    for q in [-1,1]:
        plate('Rear / deflector',[(32,36),(49,38),(59,28),(46,-9),(33,-13)],-96.5,14,violet,p,r=.88,q=q,sweep=lambda u,z:.21*(u-32))
        for z in [-4,31]:bolt(mm((-102.8,29*q,z)),.00155,'X',p,silk)
    for k in range(4):
        box('Rear / cooling fin',(-103.3,0,2+k*6),(3,43-k*2,2.5),silk,p,.44)
    box('Rear / signal',(-103.2,0,29),(1.2,24,1.6),aura,p,.25)
    sweep=lambda u,z: -u*u*.0039
    if key=='A':
        shell('Halo / sunshade',[(37,22,0,69,82),(42,19,0,75,89),(55,16,0,69,87),(65,4,0,72,76)],ice,p,1.6)
        shell('Ring / chin',[(-69,13,0,44,42),(-54,15,0,63,57),(-40,18,0,62,71),(-37,20,0,61,72)],ice,p,1.35)
    elif key=='B':
        plate('Apex / central lock',[(-19,53),(0,45),(19,53),(12,38),(0,27),(-12,38)],96,5.8,violet,p,r=.82,sweep=sweep)
        plate('Apex / fiducial',[(-1.35,44),(1.35,44),(1,36),(0,34),(-1,36)],99,.55,ink,p,r=.1)
    else:
        shell('Occipital collar',[(25,11,0,81,82),(42,10,0,81,87),(63,0,0,77,82)],plum,p,1.8)
        for x,r,m in [(96,36,black),(99,33,silk),(100,30,gloss),(102,26,plum),(104,22,basalt),(105,20,barrel),(107,14,gloss),(108,10,barrel)]:
            disk('Iris / concentric f-stop',x,0,1,r,4,m,p)
        tor('Iris / coronal emission',(105.2,0,1),25.4,1.78,aura,p)
        tor('Iris / focus ring',(108,0,1),14.7,.58,arc,p)
        disk('Iris / pupil',110,0,1,4.4,1.3,arc,p)
        disk('Iris / specular',111,4,6,1.8,.7,point,p)
        for i in range(3):
            a=2*pi*i/3+.17;tor('Iris / graduated bezel',(103,0,1),30.6,.48,ink,p,'X',a,a+1.12)
    for q in (-1,1):
        # Side pivots with a dark recess, screws and a broken illuminated actuator ring.
        for y,r,d,m in [(80,41,14,black),(86,38,14,silk),(91,36,9,violet),(96,32,5,basalt),(99,27,4,plum),(102,23,3,black),(103.6,19,2,ice if key=='A' else silk),(105,15,2,basalt)]:
            disk('Aural array',-17,q*y,0,r,d,m,p,'Y',.82)
        for j in range(6):
            a=j*pi/3
            bolt(mm((-17+29*cos(a),q*98.6,29*sin(a))),.0014,'Y',p,silk)
        tor('Arc / ear',(-17,q*101.5,0),24.8,1.02,aura,p,'Y',-.75,3.23)
        for i in range(3):
            box('Temple / intake',(-21+4*i,q*106.25,0),(1.48,.7,10),silk,p,.19,(0,-.54,0))
        hose('Braid',[mm((a,q*b,c)) for a,b,c in [(-23,80,-23),(-57,62,-41),(-68,47,-72),(-51,39,-106)]],.0047,soft,p)
        if key=='A':
            cuts=[(0,4,1.6),(20,4.2,1.8),(41,5,2.4),(57,6,2.4),(68,7,1.9),(76,9,.36)]
            visorline(p,q,'Halo / rail',[(u,h,r+4) for u,h,r in cuts],black,.3,4.5)
            visorline(p,q,'Halo / arc',cuts,aura,1)
            visorline(p,q,'Halo / edge',[(u,h+.5,r*.37) for u,h,r in cuts],arc,1.5)
            for j in range(3):box('Optical code',(91-j*1.05,q*(49+3*j),-5),(1,1,4),silk,p,.1)
            plate('Jaw / side panel',[(17,-22),(48,-26),(64,-34),(48,-51),(12,-60),(-23,-41)],65,12,ice,p,'Y',1.15,q)
        if key=='B':
            plate('Swept white brow',[(1,32),(19,56),(49,65),(73,56),(87,34),(84,27),(61,33),(23,23),(6,22)],94,13.8,ice,p,r=1.35,q=q,sweep=sweep)
            plate('Ultraviolet eyebrow',[(2,25),(32,30),(65,42),(87,37),(82,27),(53,23),(25,14),(5,15)],99.5,6.65,violet,p,r=.98,q=q,sweep=sweep)
            plate('Shadow line',[(8,14),(38,19),(72,34),(84,27),(72,20),(11,5)],100.2,3.8,black,p,r=.4,q=q,sweep=sweep)
            cuts=[(5,-.5,.65),(15,-1,2.7),(28,2,3.1),(45,7,3.9),(60,13,3.55),(73,19,2.5),(81,23,.28)]
            visorline(p,q,'Vector / rim',[(u,h,r+3.9) for u,h,r in cuts],plum,.15,4.5)
            visorline(p,q,'Vector / backlight',cuts,aura,1.28,1.5)
            visorline(p,q,'Vector / grazing core',[(u,h+.52*r,r*.32) for u,h,r in cuts],arc,1.72)
            # Slender camera cheek. Two small non-emitting optical stacks sit below the slit.
            disk('Passive stereo / bezel',89,q*26,-15.8,6.4,3.5,black,p)
            disk('Passive stereo / blue glass',90.8,q*26,-15.8,5.2,.9,barrel,p)
            disk('Passive stereo / aperture',91.2,q*26,-15.8,2.6,.6,gloss,p)
            plate('Cheek / sweep',[(8,-53),(39,-33),(75,8),(84,11),(77,-19),(54,-48),(18,-66),(9,-66)],91,11,ice,p,r=1.5,q=q,sweep=lambda u,z:-u*u*.0047+.13*z)
            plate('Cheek / dark insert',[(14,-53),(47,-31),(67,-11),(56,-30),(30,-51),(14,-59)],97.2,1.5,plum,p,r=.27,q=q,sweep=lambda u,z:-u*u*.0047+.13*z)
            plate('Temporal support',[(-25,-29),(26,-10),(71,6),(65,-15),(45,-39),(1,-56),(-39,-42)],67,18,iris,p,'Y',1.55,q)
            plate('Intake wing',[(-29,19),(-19,43),(-57,79),(-129,112),(-115,85),(-69,20),(-36,-8)],77,14,plum,p,'Y',1.28,q,sweep=lambda u,z:.39*(z-25))
            plate('Aft antenna shell',[(-38,28),(-59,61),(-126,108),(-101,71),(-75,29),(-42,5)],85,5.4,violet,p,'Y',.74,q,sweep=lambda u,z:.39*(z-25))
            plate('Aft antenna / knife edge',[(-29,40),(-56,76),(-130,113),(-94,87),(-64,65),(-48,33)],86,3.8,ice,p,'Y',.65,q,sweep=lambda u,z:.39*(z-25))
            plate('Aft antenna / light',[(-48,29),(-92,76),(-84,64),(-54,27)],88,1.2,aura,p,'Y',.22,q,sweep=lambda u,z:.39*(z-25))
        if key=='C':
            plate('Jowl / clamshell',[(10,-56),(38,-26),(51,33),(79,49),(82,-10),(67,-48),(32,-67)],86,14,basalt,p,r=1.45,q=q,sweep=sweep)
            plate('Chevron / jowl',[(38,-42),(60,-8),(80,6),(76,-11),(56,-43),(26,-61)],95,5.4,violet,p,r=.71,q=q,sweep=sweep)
            plate('Subcarrier shield',[(-15,-29),(18,-10),(59,-5),(37,-32),(-8,-57),(-32,-36)],68,12,ice,p,'Y',1.5,q)
            for k in range(3):
                u=47+k*8
                box('Sensor array',(99-u*u*.0039,q*u,5+k*3),(3,3,11),arc if k==1 else iris,p,.5,(.36*q,.01,-.35*q))
            if q<0:
                for x0,z0 in [(-69,133),(-80,99)]:
                    rail('Directional antenna',mm((x0+18,q*57,14)),mm((x0,q*57,z0)),.0038,basalt,p)
                    disk('Antenna marker',x0,q*57,z0,3.7,6,iris,p,'Z')
        if key!='A':
            for k in range(3):box('Chin / radiator',(81,q*(6+4*k),-52-k*.12),(5,1.7,14),silk,p,.42,(0,-.34,0))
    if key=='B':
        plate('Chin / keel',[(-20,-36),(0,-42),(20,-36),(14,-59),(6,-71),(-6,-71),(-14,-59)],78,9,basalt,p,r=1.2,sweep=lambda u,z:.20*(z+48))
        box('Chin / datum',(84,0,-56),(2,3,9),iris,p,.4,(0,.2,0))
    if key=='B':
        plate('Crown / centre spine',[(-87,59),(-48,89),(-24,94),(12,91),(56,81),(91,55),(97,46),(86,42),(57,67),(-19,82)],0,30,violet,p,'Y',1.65)
        plate('Crown / dorsal recess',[(-60,81),(-19,95),(17,91),(53,82),(83,61),(48,74),(13,84),(-25,89)],0,10,basalt,p,'Y',.78)
        for q in [-1,1]:
            for k in range(3):box('Crown / thermal ports',(-33+k*9,q*49,87),(4,13,3.5),basalt,p,.7,(-.34*q,0,.03*q))
    return p

def livery(objs,key):
    darks={white:ice,bone:frost,orange:violet,gun:basalt,dark:basalt,rubber:soft,alu:silk,titan:silk,cyan:aura}
    # Main panel, shadow, and accents. Small ID text is printed in contrasting ink.
    scheme={
        'Deltoid':(ice,violet,black), 'Hi vis band':(iris,black,iris),
        'Upper arm':(frost,basalt,basalt), 'Brachial fins':(basalt,silk,iris),
        'Ulna / guard':(ice,ice,basalt), 'Palm guard':(white,basalt,basalt),
        'Wrist ring':(frost,violet,silk), 'Hip shield':(frost,basalt,black),
        'Quadricep':(ice,ice,basalt),'Leg rail':(frost,basalt,black),'Leg rail insert':(violet,violet,violet),
        'Tibia | shell':(frost,basalt,basalt),'Shin guard':(ice,ice,basalt),'Patella':(ice,violet,violet),
        'Toe cap':(ice,basalt,black),'Pelvic harness':(ice,frost,basalt),
        'Shoulder lock':(plum,black,ice),'Backpack':(ice,basalt,plum),
        'Upper thorax':(ice,black,basalt),'Thoracic rib':(frost,basalt,black),
        'Articulated abdomen':(frost,silk,basalt),'Lock release':(iris,violet,iris),
    }
    for o in objs:
        if o.type not in ('MESH','FONT','CURVE') or not o.material_slots:continue
        name=o.name.split('.')[0]
        if name in ['Pectoral shield','Pectoral recess','Pectoral indicator','Link heartbeat','Clavicle ports','01','02','ODY-01','A S T E R I A    /    E V A']:
            bpy.data.objects.remove(o,do_unlink=True);continue
        sm=o.material_slots[0];m=sm.material
        new=darks.get(m,m)
        for base,opts in scheme.items():
            if name.startswith(base):new=opts['ABC'.index(key)]
        if o.type=='FONT':new=basalt if key=='A' or (key=='B' and name in ('L','R')) else ink
        if name.startswith('Drive / output stage') and m==orange:new=iris
        sm.link='OBJECT';sm.material=new

def body(b,key):
    t=b['torso_link']
    collection(key+'  /  06   ARMOUR   •   '+styles[key])
    typ='ABC'.index(key)
    W=(ice,ice,basalt)[typ];P=(ice,violet,basalt)[typ]
    pelvis=b['pelvis']
    box('Dorsal pack / plate',(-139.5,0,259),(9,89,53),black,t,3.1)
    graphic('Dorsal pack / serial','01',(-144.3,0,263),42,ink,t,.78,1.04,'-X')
    graphic('Dorsal pack / ID','O D Y S S E Y',(-144.35,0,241.5),7.7,ink,t,.92,1,'-X')
    for q in [-1,1]:
        plate('Dorsal / fairing',[(45,269),(59,286),(72,281),(76,193),(58,155),(45,146)],-139,15,ice if key!='C' else violet,t,r=2.35,q=q)
        plate('Dorsal / intake',[(51,269),(60,276),(64,273),(64,188),(54,167),(51,169)],-147,5,plum,t,r=1,q=q)
        box('Dorsal / arc light',(-150,q*58,231),(2.4,3.5,56),aura,t,.57)
        knee=b[('right' if q<0 else 'left')+'_knee_link']
        plate('Calf / outer fairing',[(5,-76),(25,-88),(29,-147),(18,-221),(11,-214)],-31,12,basalt,knee,r=1.33,q=q)
        plate('Calf / telltale',[(8,-96),(19,-104),(19,-148),(14,-187),(11,-169)],-37,4,violet,knee,r=.74,q=q)
        for k in range(3):box('Calf / vents',(-40,q*14,-108-k*7),(2,7,2),black,knee,.34)
    for i in range(4):
        z=12+11*i
        shell('Waist / protective bellows',[(z-9,0,0,56,57),(z-6,0,0,62,63),(z,0,0,62,63),(z+1,0,0,57,58)],black if i%2 else basalt,pelvis,1.35)
    for q in [-1,1]:
        plate('Pelvis / shield',[(3,-61),(31,-55),(63,-60),(66,-85),(25,-115),(4,-113)],65,13,frost if key!='C' else basalt,pelvis,r=1.55,q=q,sweep=lambda u,z:-.004*u*u)
        plate('Pelvis / diagonal cut',[(12,-74),(49,-66),(56,-71),(11,-88)],72,4,plum if key=='A' else violet,pelvis,r=.63,q=q,sweep=lambda u,z:-.004*u*u)
        plate('Flank / bevel',[(45,96),(78,106),(86,167),(68,159)],55,12,plum,t,r=1.5,q=q,sweep=lambda u,z:-.001*u*u)
        hip=b[('right' if q<0 else 'left')+'_hip_yaw_link']
        plate('Femoral drive / side',[(21,-57),(38,-17),(48,-20),(54,-85),(44,-132),(26,-150)],24,20,iris if key!='C' else plum,hip,r=1.8,q=q,sweep=lambda u,z:.41*(z+74))
        plate('Femoral drive / knee insert',[(26,-96),(38,-63),(46,-65),(39,-121),(24,-141)],34,4,basalt,hip,r=.56,q=q,sweep=lambda u,z:.41*(z+74))
        arm=b[('right' if q<0 else 'left')+'_shoulder_yaw_link']
        plate('Bicep / casing',[(-12,1),(17,5),(33,-16),(28,-58),(6,-65),(-21,-46)],34,11,plum if key!='A' else violet,arm,'Y',1.4,q)
        for k in range(2):
            box('Bicep / registration',(3+k*8,40*q,-32),(3.2,1,32),iris if key!='A' else ink,arm,.3,(0,.22,0))
    plate('Thorax / black seat',[(-9,156),(-82,185),(-100,243),(-78,274),(78,274),(100,243),(82,185),(9,156)],89,18,black,t,r=3.6,sweep=lambda u,z:-.0012*u*u)
    plate('Thorax / keystone',[(-11,151),(-62,201),(-45,254),(45,254),(62,201),(11,151)],99.2,14,basalt,t,r=2.45)
    for q in [-1,1]:
        for zz in range(3):
            box('Intake / lamella',(107.2,q*(14+zz*5),186+zz*6),(4,17,2.8),silk,t,.35,(q*.5,0,0))
        plate('Upper breastplate',[(3,257),(43,280),(87,270),(108,248),(91,212),(58,192),(30,205),(6,230)],100,13,W,t,r=2,q=q,sweep=lambda u,z:-.00098*u*u)
        if key=='A':
            plate('Arc / trailing edge',[(6,226),(60,204),(96,227),(89,205),(55,184),(15,202)],104.2,7,iris,t,r=.82,q=q,sweep=lambda u,z:-.0011*u*u)
        else:
            plate('Sweep / layered clavicle',[(5,248),(47,268),(88,263),(98,252),(64,246),(39,237),(14,226)],107,6.3,violet if key=='B' else plum,t,r=1.1,q=q,sweep=lambda u,z:-.001*u*u)
            plate('Clavicle / slot',[(15,246),(54,261),(79,259),(34,248),(18,240)],111.5,1.7,black,t,r=.35,q=q,sweep=lambda u,z:-.001*u*u)
            plate('Clavicle / signal',[(21,245),(52,258),(65,258),(22,242)],112.6,1,aura,t,r=.19,q=q,sweep=lambda u,z:-.001*u*u)
            plate('Lower breastplate',[(16,205),(48,199),(94,225),(81,194),(48,177),(17,192)],99,10,plum if key=='B' else violet,t,r=1.4,q=q,sweep=lambda u,z:-.001*u*u)
        # Fasteners are placed on the new armour rather than the original sticker.
        for u,z in [(84,232),(40,210)]:
            bolt(mm((106.9-.00098*u*u,q*u,z)),.0015,'X',t,basalt if key!='C' else silk)
        sh=b[('right' if q<0 else 'left')+'_shoulder_roll_link']
        if key!='A':
            shell('Shoulder / aero shell',[(-46,1,q*11,46,48),(-14,-1,q*13,55,53),(16,-4,q*10,54,54),(40,-11,q*7,42,46),(52,-20,q*6,25,28)],violet if key=='B' else basalt,sh,1.78,.59,28)
            plate('Shoulder / chamfer',[(2,39),(34,37),(58,22),(68,-20),(65,-35),(46,-16),(24,8),(2,14)],49,12,ice if key=='C' else iris,sh,r=1.6,q=q,sweep=lambda u,z:-u*u*.003-.18*z)
            plate('Shoulder / split line',[(17,27),(40,24),(56,11),(60,0),(38,18),(14,21)],56,2,plum if key=='C' else black,sh,r=.42,q=q,sweep=lambda u,z:-u*u*.003-.18*z)
            for y,r,d,m in [(63,30,8,black),(68,25,4,silk),(71,21,3,basalt),(73,15,2,plum),(74.4,11,1.8,black)]:
                disk('Drive cover',-3,q*y,-2,r,d,m,sh,'Y',.84)
            tor('Actuator / indicator',(-3,q*73.2,-2),18,.74,aura,sh,'Y',-.48,3.76)
            plate('Shoulder / floating tag',[(-14,-2),(17,-3),(28,-23),(19,-40),(-13,-39),(-18,-17)],53,6,basalt if key=='B' else violet,sh,r=1.12,q=q)
        graphic('ID / serial','01' if q<0 else '02',(56.5 if key!='A' else 53,0,-20),19,ink if key!='A' else black,sh,.78)
        for j in range(3):
            box('ID / telemetry',(56.4 if key!='A' else 52.2,q*(j*5-4),-32),(1,3,1.35),aura if j==0 else silk,sh,.14)
        fore=b[('right' if q<0 else 'left')+'_elbow_link']
        shellMat=violet if key!='C' else plum
        plate('Forearm / side rail',[(35,-19),(44,14),(94,19),(111,8),(97,-9),(49,-27)],35,7,shellMat,fore,'Y',.9,q)
        knee=b[('right' if q<0 else 'left')+'_knee_link']
        plate('Shin / vector stripe',[(10,-198),(23,-142),(30,-87),(37,-72),(32,-144),(21,-191),(11,-216)],54,6,(iris,violet,plum)[typ],knee,r=.72,q=q)
        if key=='B':
            plate('Shoulder / ceramic edge',[(6,30),(18,45),(49,33),(64,13),(62,8),(38,22)],47,6,ice,sh,r=.83,q=q,sweep=lambda u,z:-u*u*.003-.13*z)
    plate('Thorax / central recess',[(-29,241),(0,255),(29,241),(16,194),(0,179),(-16,194)],109,8,black,t,r=1.6)
    plate('Thorax / flight badge',[(-23,238),(0,248),(23,238),(13,207),(0,197),(-13,207)],114,3.4,basalt,t,r=1.05)
    for q in (-1,1):
        plate('ODYSSEY / sigil',[(1.5,241),(14.5,233),(2,215),(2,222),(8.4,232),(1.5,236)],116.5,1.2,aura,t,r=.28,q=q)
    graphic('S/N / chest','ODY-01',(116.2,0,210),8.25,ink,t,.74,1.10)
    for side in [-1,1]:
        txt='AST-03' if side<0 else 'EVA-01'
        g=graphic('Hull / stencil',txt,(102.97,side*68,222),6.05,ink if key=='C' else basalt,t,.85)
        g.rotation_euler.z += .12*side
def unit(key,offset=0,yaw=0,stage=True):
    before=set(bpy.data.objects);oldcols=set(bpy.data.collections)
    b=ody.rig();t=b['torso_link']
    ody.torso(t,b['pelvis']);collection(key+'  /  05   LIMBS')
    for q in [-1,1]:ody.limbs(b,q)
    livery(set(bpy.data.objects)-before,key)
    head(t,key);body(b,key)
    container=bpy.data.collections.new(key+'    /    ODY-01   •   '+styles[key])
    scene.collection.children.link(container)
    for col in set(bpy.data.collections)-oldcols-{container}:
        container.children.link(col);scene.collection.children.unlink(col)
    if stage:
        root=bpy.data.objects.new('Turntable '+key,None);container.objects.link(root)
        root.location=(0,offset,0);root.rotation_euler.z=yaw
        for o in b.values():o.parent=root
    bpy.context.view_layer.update()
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
    area('Poster / light',(-.99,0,.93),(-2.05,0,.77),17,.36,3,(.243,.228,.48))
    area('Portrait / bounce',(1.15,1.8,1.71),(0,0,1.20),18,.47,1.89,(.95,.99,1))
    area('Low bounce',(1.5,-.22,.14),(0,0,.41),6.5,.32,2.4,(.65,.61,1))
    scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.12,.125,.165,1)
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
    bpy.data.texts.new('ABOUT').write('ODYSSEY / ODY-01     •     VIOLET\n\nThe armour is visual only. The G1 body transforms are sampled from an untrained MuJoCo servo rehearsal. 25 fps, 1–251 inclusive. The visor follows the torso. No physical sensors, grasping or orbital dynamics are added. Use F12 for Cycles.\n\nUnitree Robotics G1 mechanical parts via MuJoCo Menagerie. See included license.\n')
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/(file+'.blend')),compress=True)
scene.frame_set(49)
scene.cycles.denoiser='OPTIX' if scene.cycles.device=='GPU' else 'OPENIMAGEDENOISE'
scene.render.use_persistent_data=True;scene.cycles.max_bounces=4
if 'compare' in args:
    groups={}
    for num,key in enumerate(styles):
        print('BUILD',key,flush=True)
        groups[key]=unit(key,(num-1)*.64,.43)[1]
    studio()
    close=ortho('01  /  Visual review',(0,0,1.055),1.908,(6,0,.26))
    wide=ortho('02  /  Lineup',(0,0,.681),2.105,(6,0,.25))
    if 'save' in args:pin(close,49,3840,1440,'Three_Studies')
    if 'fileonly' in args:pass
    elif 'draft' in args:
        render(close,49,'preview',1800,690,10)
        render(wide,49,'base',1320,970,9)
    else:
        render(close,49,'Trio',3840,1480,40)
        render(wide,49,'Lineup',3024,2180,32)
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
    cameras['Face']=camera('07  /  HELMET',(1.137,-.489,1.192),(.01,-.019,1.171),70,8)
    cameras['Cover']=camera('08  /  LIFTOFF',(1.745,-.923,.893),(.0,-.033,1.017),50,5.6)
    cameras['Tower']=camera('09  /  BODY',(2.68,-1.035,.734),(.0,.0,.704),64,8)
    cameras['Near']=camera('10  /  SIGNAL',(1.511,-.696,1.016),(.002,-.05,1.105),60,6.3)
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
        for n,fr,w,h in [('Cover',94,1280,720),('Face',49,1120,630),('Tower',48,630,900),('Near',92,1200,650)]:
            render(cams[n],fr,name+'_'+n+'_trial',w,h,12)
    elif 'final' in args:
        for n,fr,w,h in [('Cover',94,3840,2160),('Face',49,2880,1620),('Tower',48,2100,3000),('Near',92,3200,1740),('Bay',150,3200,1800)]:
            if len([a for a in args if a in cams]) and n not in args:continue
            render(cams[n],fr,name+'_'+n,w,h,42 if n!='Face' else 52)
if 'sheet' in args:
    for num,yaw in enumerate([0,pi/2,pi]):
        root,group=unit(sel,(num-1)*.665,yaw)
    studio()
    c=ortho('Angles / F R B',(0,0,.687),2.04,(6,0,0))
    render(c,1,styles[sel]+'_Ortho'+('_trial' if 'draft' in args else ''),1360 if 'draft' in args else 3264,1000 if 'draft' in args else 2400,10 if 'draft' in args else 40)
if 'spin' in args:
    b,group=unit(sel)
    stage=b['pelvis'].parent
    scene.frame_set(1)
    for o in b.values():
        P=o.location.copy();Q=o.rotation_quaternion.copy()
        o.animation_data_clear();o.location=P;o.rotation_quaternion=Q
    studio()
    scene.camera=ortho('Inspection turntable',(0,0,.68),1.511,(6,0,.41))
    for idx,a in ((1,0),(73,2*pi)):
        stage.rotation_euler.z=a;stage.keyframe_insert(data_path='rotation_euler',frame=idx,index=2)
    for curve in stage.animation_data.action.fcurves:
        for k in curve.keyframe_points:k.interpolation='LINEAR'
    scene.render.resolution_x=840;scene.render.resolution_y=1200;scene.frame_start=1;scene.frame_end=72
    scene.render.image_settings.file_format='JPEG';scene.render.image_settings.quality=95
    scene.render.filepath=str(OUT/('spin_'+sel)/'azimuth_')
    scene.cycles.samples=14;scene.cycles.use_adaptive_sampling=False;scene.cycles.max_bounces=3
    scene.render.use_overwrite=True
    def completed(sc):
        if sc.frame_current%12==0:print('AZIMUTH',sc.frame_current,flush=True)
    bpy.app.handlers.render_write.append(completed)
    scene.frame_set(1)
    bpy.ops.render.render(animation=True)
