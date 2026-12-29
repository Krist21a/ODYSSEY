"""ASTERIA habitat, local tangent deck. Reuses plan boundaries and obstacle footprints."""
from kit import *
import numpy as np
A=json.loads(Path('maps/deck.json').read_text(encoding='utf8'))
s.name='ASTERIA   /   Habitat 01   •   Wake'
rng=random.Random(2087);rnd=rng.uniform;pick=rng.choice
gname={k:r['n']+'    /   '+r['en'].title() for k,r in A['rooms'].items()}
def group(k):return gname.get(k,'09    /   Links')
batches={}
def batch(k,label='Architecture',r=.02):
    if (k,label) not in batches:batches[k,label]=Batch(group(k),label,r)
    return batches[k,label]
def finish():
    for b in batches.values():b.flush()
    batches.clear()
ivory=mat('Alumina',(.69,.72,.73),.33,.32)
mist=mat('Wall cladding',(.415,.479,.507),.38,.34)
ti=mat('Titanium',(.23,.297,.326),.66,.32)
steel=mat('Steel',(.092,.126,.155),.72,.33)
night=mat('Basalt',(.04,.053,.07),.31,.43)
rub=mat('Rubber',(.011,.017,.022),.21,.59)
fog=mat('Pale armour',(.385,.427,.431),.25,.37)
deck=mat('Deck / ice',(.244,.313,.347),.36,.46)
iron=mat('Deck / metal',(.14,.177,.206),.46,.415)
ash=mat('Deck / service',(.101,.136,.17),.26,.475)
bronze=mat('Molybdenum',(.356,.248,.144),.71,.29)
paint=mat('Cadmium',(.954,.37,.058),.21,.37)
copper=mat('Oxide',(.58,.114,.026),.32,.4)
glass=mat('Glass',(.021,.069,.088),.56,.1)
ice=mat('Horizon',(.368,.741,1),em=8.9)
white=mat('White light',(.75,.88,1),em=10)
gold=mat('Standby',(1,.383,.055),em=8)
red=mat('Alarm',(1,.043,.006),em=12.7)
aqua=mat('Pulse',(.051,.92,.67),em=7)
world((.133,.221,.336),.38)
# Architectural cutaway sits on a recessed drafting board.
b=Batch('10    /   Plinth','Datum grid')
base=mat('Board',(.002,.004,.008),.15,.96)
base.node_tree.nodes.get('Principled BSDF').inputs['Specular IOR Level'].default_value=.024
rule=mat('Datum',(.014,.024,.035),.28,.63)
b.box((0,0,-4.22),(510,510,.4),base)
for i in range(-20,21):
    b.box((10*i,0,-4.009),(.045,405,.009),rule)
    b.box((0,10*i,-4.009),(405,.045,.009),rule)
    for j in range(-14,16):
        if (i+j)%2:continue
        b.box((i*10,j*10,-4),(.63,.046,.01),ti)
        b.box((i*10,j*10,-4),(.046,.63,.01),ti)
b.flush()
def clip(p,lim,ax,sgn):
    out=[]
    for a,b in zip(p,p[1:]+p[:1]):
        if (a[ax]-lim)*sgn>=0:out.append(a)
        if (a[ax]-lim)*(b[ax]-lim)<0:
            u=(lim-a[ax])/(b[ax]-a[ax]);out.append(tuple(i+u*(j-i) for i,j in zip(a,b)))
    return out
def arc(b,x,y,r,z,w,m,n=96,a0=0,a1=tau):
    for i in range(n):
        a=a0+(a1-a0)*i/n;c=a+(a1-a0)/n
        b.beam((x+r*cos(a),y+r*sin(a),z),(x+r*cos(c),y+r*sin(c),z),w,w,m)
# Walls are cut away at the level of the lintel.
for cell in A['cells']:
    k=cell['k'];p=cell['poly'];x,y,u,v=cell['box']
    b=batch(k,'Deck and sill',.008)
    b.slab(p,-.043,3.82,night)
    b.slab(p,-.041,.32,steel)
    m=dict(W=fog,C=deck,O=deck,V=iron,T=iron,S=ash,F=ash,R=iron).get(k,iron)
    nx=max(1,round((u-x)/2.7));ny=max(1,round((v-y)/2.7))
    for i in range(nx):
        for j in range(ny):
            part=p
            for axis,v0,v1,n,a in [(0,x,u,nx,i),(1,y,v,ny,j)]:
                lo=v0+(v1-v0)*a/n+.018;hi=lo+(v1-v0)/n-.036
                part=clip(clip(part,lo,axis,1),hi,axis,-1)
            if len(part)>2:b.slab(part,0,.052,m if rnd(0,1)>.065 else (iron if m!=iron else ash))
    b=batch(k,'Wayfinding',0)
    if len(k)==2:
        horiz=u-x>v-y
        L,W=(u-x,v-y) if horiz else (v-y,u-x)
        basis=(X,Y,Z) if horiz else (Y,-X,Z)
        mid=V(((x+u)*.5,(y+v)*.5,0))
        for q in [-1,1]:
            for off,w,r in [(1.77,.074,ivory),(1.57,.09,paint if k in ['SF','FR','WS','RT','CF'] else mist),(W*.5-.84,.38,night),(W*.5-.72,.043,ti)]:
                b.box(mid+basis[1]*(off*q)+Z*.009,(L-.02,w,.013),r,basis)
            for j in range(int(L/3)):
                a=mid+basis[0]*(1.7+j*3-L*.5)+basis[1]*((W*.5-.93)*q)
                b.box(a+Z*.016,(1.8,.085,.018),red if k=='CF' else gold if k in ['SF','FR'] else ice,basis)
        for j in range(int(L/5)):
            a=mid+basis[0]*(2+j*5-L*.5)+Z*.018
            for q in [-1,1]:b.beam(a+basis[1]*q*.34,a+basis[0]*.23,.058,.058,ivory)
# Individual room motifs and working areas.
for k in ['W','C','T','F','S','R','V','O']:
    x,y=A['points'][k];b=batch(k,'Wayfinding',0)
    if k=='C':
        b.tube((0,0,.002),(0,0,.013),5.49,ash,96)
        b.tube((0,0,.014),(0,0,.023),3.2,iron,96)
        for r,w,m in [(3,.061,ivory),(5.54,.104,steel),(5.78,.056,ice),(7.95,.097,ivory),(8.31,.113,paint),(13,.11,steel)]:
            arc(b,x,y,r,.033,w,m)
        for j in range(48):
            a=tau*j/48;d=V((cos(a),sin(a),0))
            b.beam(d*6.1+Z*.04,d*(7.72 if j%6==0 else 6.65)+Z*.04,.105,.042,ivory)
        for j in range(4):
            a=pi*.5*j
            arc(b,0,0,4.81,.055,.14,gold if j==3 else white,18,a-.57,a+.57)
            d=V((cos(a),sin(a),0));t=V((-sin(a),cos(a),0))
            for q in [-1,1]:b.box(d*13.17+t*q*2.5+Z*.018,(7.55,.104,.022),paint if j==3 else ivory,(d,t,Z))
    if k=='W':
        for q in [-1,1]:
            for dy,w,ma in [(2.85,.058,steel),(3.17,.405,night),(3.21,.15,ti),(3.62,.04,paint),(4.81,.06,ivory)]:
                b.box((-61,q*dy,.009),(33.97,w,.017),ma)
            for j in range(15):
                xx=-76+j*2.14
                b.box((xx,q*3.15,.021),(1.71,.092,.015),white)
                for a in range(13):b.box((xx+a*.135-.68,q*3.27,.025),(.035,.172,.013),steel)
        b.tube((-60,0,.006),(-60,0,.028),1.86,steel,80)
        b.tube((-60,0,.028),(-60,0,.032),1.55,iron,80)
        for r,w,ma in [(1.21,.023,mist),(1.57,.033,ice),(1.81,.065,night),(2,.018,steel),(2.29,.04,ivory)]:
            arc(b,-60,0,r,.038,w,ma)
        for j in range(60):
            a=tau*j/60;d=V((cos(a),sin(a),0));c=V((-60,0,.047))
            b.beam(c+d*1.655,c+d*1.76,.044,.014,paint if j%5==0 else ti)
    if k in 'FSRT':
        for q in [-1,1]:
            if k!='T':
                b.box((x+.5,y+q*2.65,.014),({'S':29,'R':30,'F':52}[k],.12,.02),paint)
                for j in range(-11,12):
                    xx=x+j*1.18
                    b.box((xx,y+q*2.22,.012),(.63,.083,.018),ivory)
            if k!='F':
                b.box((x+q*2.34,y,.014),(.115,{'S':23,'R':27,'T':27}[k],.014),paint if k!='T' else ivory)
    if k=='T':
        b.box((74,1,.011),(7,27,.019),rub)
        for q in [-1,1]:b.box((74+1.41*q,1,.068),(.18,27,.134),ti)
        b.box((69.8,1,.012),(.45,26,.022),paint)
        for i in range(43):b.box((69.83,i*.608-11.85,.03),(.47,.18,.016),night)
    if k=='V':
        for q in [-1,1]:b.box((0,58+q*2.12,.013),(57.8,.08,.022),mist)
    if k=='O':
        for q in [-1,1]:
            b.box((q*3.8,35,.01),(.44,22,.019),steel)
            b.box((q*3.8,35,.027),(.067,22,.012),ice)
finish()
# Panels, skirting, structural frames. Positive local Y always points into the rooms.
for wall in A['walls']:
    k=wall['k'];a=V((*wall['a'],0));v=V((*wall['b'],0))-a
    l=v.length;d=v.normalized();n=Z.cross(d)
    b=batch(k,'Hull',.02)
    def pl(x,y,z,w,h,t,m):
        b.box(a+d*x+n*y+Z*z,(w,h,t),m,(d,n,Z))
    iswindow=(k=='V' and a.y==65 and not v.y) or (k=='O' and not v.x)
    h=.99 if iswindow else 2.18 if len(k)==2 else 2.65
    pl(l*.5,0,h*.5,l+.065,.56,h,steel)
    pl(l*.5,0,-.63,l+.059,.69,.86,ti)
    pl(l*.5,0,-1.07,l+.071,.72,.076,paint if k in ['F','S','R'] else mist)
    pl(l*.5,0,h+.04,l+.06,.8,.18,ivory)
    pl(l*.5,0,h+.14,l+.02,.17,.043,ti)
    pl(l*.5,.294,.245,l,.125,.37,night)
    npan=max(1,round(l/3.9));w=l/npan
    for i in range(npan):
        u=(i+.5)*w
        for q in [-1,1]:
            pl(u,.293*q,h*.58,w-.175,.11,h*.65,mist if q==1 else ti)
        pl(u,.35,h*.34,w-.2,.03,.13,steel)
        pl(u,.328,.118,w*.68,.11,.059,gold if k in ['F','S','R','SF','FR','RT'] else ice)
        pl(u,-.303,-.54,w-.11,.115,.46,pick([steel,iron,ash]))
        if i%3!=1:pl(u,-.38,-.45,w*.61,.044,.07,ti)
        if not iswindow and w>2.25:
            pl(u,.352,h*.705,w*.87,.053,h*.29,fog if i%3 else deck)
            pl(u,.383,h*.638,w*.81,.03,.066,ti)
            pl(u+.21*w,.387,h*.759,w*.24,.052,.154,night)
            pl(u+.23*w,.418,h*.761,w*.129,.023,.048,ice if i%4 else gold)
            pl(u-.32*w,.36,h*.49,.09,.075,.31,steel)
        if i%2==0 or w>4:
            pl(u-w/2,-.028,(h-3.58)*.5,.35,1.04,h+3.6,night)
            pl(u-w/2,-.05,h+.15,.47,1.27,.14,mist)
            pl(u-w/2,-.49,-.08,.28,.32,1.67,paint if k in ['F','S','R'] else mist)
        if iswindow:
            pl(u,.08,h+.145,w*.88,.09,.105,ice)
            pl(u-w*.5,0,2,.12,.18,2.15,ti)
            pl(u,0,3.09,w,.14,.12,ivory)
# Split the emergency door into a separate switchable object.
b=Batch('09    /   Links','BULKHEAD   /   Closed',.018)
for q in [-1,1]:
    x=q*2.47
    b.box((x,-22.5,2.25),(4.92,.78,4.5),steel)
    for sign in [-1,1]:
        b.box((x,-22.5+sign*.419,2.21),(4.54,.11,3.99),copper)
        for j in range(5):
            b.box((x,-22.5+sign*.49,.46+j*.79),(4.36,.043,.64),paint if j==3 else iron)
    b.box((q*.175,-22.5,2.35),(.18,1.04,4.5),red)
    b.box((x,-22.5,4.562),(4.29,.42,.146),red)
b.flush()
# Fit-out. Footprints come from the same list as the MuJoCo proxies.
def container(b,x,y,z,w,d,h,m):
    b.box((x,y,z+h*.49),(w-.17,d-.17,h*.94),m)
    for q in [-1,1]:
        for t in [-1,1]:
            b.box((x+q*(w-.21)/2,y+t*(d-.21)/2,z+h*.5),(.21,.21,h),ti)
        b.box((x,y+q*(d-.12)/2,z+h-.124),(w,.125,.218),steel)
        b.box((x+q*(w-.12)/2,y,z+h-.124),(.125,d,.218),steel)
    for j in range(13):
        xx=x+(j-6)*(w-.7)/12
        b.box((xx,y,z+h-.087),(.19,d-.58,.099),m)
        for t in [-1,1]:b.box((xx,y+t*(d-.194)/2,z+.5*h),(.15,.187,h-.56),m)
    b.box((x+w*.289,y,z+h-.024),(.21,d-.6,.034),ivory)
for p in A['props']:
    k,t,x,y,w,d,h=(p[j] for j in ('k','t','x','y','w','d','h'))
    b=batch(k,'Equipment',.028)
    def box(a,c,z,l,e,f,m):
        b.box((x+a,y+c,z),(l,e,f),m)
    if t=='bay':
        q=1 if y>0 else -1
        live=x==-63.6 and q==-1
        box(0,0,.17,w,d,.34,night)
        box(0,.83*q,1.81,w-.33,2.36,3.3,steel)
        box(0,.91*q,3.316,w-.16,2.53,.29,ivory)
        box(0,1.14*q,3.51,w-.64,.93,.158,iron)
        for j in range(-5,6):box(j*.17,1.14*q,3.598,.073,.85,.044,rub)
        box(0,-q*.413,1.73,1.99,.157,2.6,night)
        for f in [-1,1]:
            box(f*1.246,-q*.72,1.86,.47,2.66,3.59,ivory if live else mist)
            box(f*1.267,-q*2.079,1.44,.38,.095,1.69,ti)
            box(f*1.27,-q*2.126,2.54,.19,.075,.387,gold if live else steel)
            box(f*1.003,-q*1.54,1.92,.047,.128,2.54,white if live else ice)
            box(f*.752,-q*.54,1.68,.213,.21,2.133,ti)
            for j in range(4):
                box(f*.587,-q*.7,.81+j*.622,.47,.416,.18,steel)
            b.beam((x+f*1.27,y-q*1.965,.81),(x+f*1.27,y-q*2.38,.237),.261,.215,ti)
        box(0,-q*1.21,.359,1.69,1.97,.141,iron)
        box(0,-q*2.144,.419,1.66,.113,.075,gold if live else mist)
        box(0,-q*.926,3.332,2.51,1.61,.442,mist)
        box(0,-q*1.74,3.36,1.77,.067,.16,white if live else glass)
        if not live:
            box(0,-q*1.82,1.727,1.98,.15,2.61,glass)
            box(0,-q*1.91,1.018,1.93,.12,1.17,deck)
            for j in range(5):box(-.5+j*.23,-q*1.989,1.052,.123,.08,.41,steel)
            for f in [-1,1]:
                box(.843*f,-q*1.927,2.014,.076,.072,1.91,ti)
                box(.831*f,-q*1.97,1.578,.087,.071,.322,bronze)
                box(1.27*f,-q*2.135,2.687,.16,.058,.059,ice if x==-72 else gold)
                box(1.27*f,-q*2.14,1.948,.32,.051,.48,night)
                for j in range(4):box(1.27*f,-q*2.169,1.79+j*.084,.237,.028,.031,mist)
            box(0,-q*1.924,1.788,1.412,.081,.111,ti)
            box(0,-q*1.976,1.788,1.146,.044,.045,ice if x==-72 else rub)
            for j in range(12):box(-.683+j*.123,-q*1.986,.556,.063,.078,.066,ti)
        else:
            light('Open berth',(x,y-q*1.22,2.96),(x,y-q*1.31,.2),105,(.34,.692,1),(1.3,.6))
    if t=='pier':
        b.tube((x,y,0),(x,y,h),1.32,steel,12)
        for z,r,u,m in [(.6,1.39,1,ivory),(1.3,1.337,.137,ice),(3.36,1.33,3.81,mist),(4.45,1.36,.66,night),(5.42,1.397,.165,ivory),(5.51,1.119,.1,iron)]:
            b.tube((x,y,z-u/2),(x,y,z+u/2),r,m,12)
    if t in ['seat','scope','desk']:
        box(0,0,h*.408,w*.91,d*.84,h*.816,night)
        box(0,0,h*.854,w,d,h*.207,ivory if t!='desk' else ti)
        if t=='seat':
            n=round(max(w,d))
            for j in range(n):
                if w>d:box((j-(n-1)*.5)*w/n,0,.983,w/n-.092,d*.75,.11,iron)
                else:box(0,(j-(n-1)*.5)*d/n,.983,w*.84,d/n-.079,.11,iron)
        elif t=='desk':
            box(0,0,h,w*.908,d*.827,.242,iron)
            for i in range(4):box(-2.4+i*1.59,0,h+.163,1.46,2.72,.276,pick([paint,mist,deck,ash]))
            box(0,1.53,h+.141,w*.79,.11,.18,gold)
        else:
            box(0,0,h,w*.75,d*.93,.118,glass)
            box(-.676 if x>0 else .676,0,h+.087,.057,d*.822,.044,ice)
    if t=='crate':
        n=2 if h>4 else 1
        for j in range(n):container(b,x,y,j*h/n,w,d,h/n,pick([copper,paint,ti,ivory,steel,iron]))
    if t=='crane':
        box(0,0,.36,w,d,.72,night)
        for q in [-1,1]:
            box(0,q*1.53,h*.5,1.43,.72,h,paint)
            for j in range(5):box(0,q*1.53,.74+j,1.55,.84,.27,steel)
        box(0,0,h-.03,2.41,4.7,.67,mist)
    if t=='rack':
        for j in range(4):
            box(0,0,.149+j*.964,w,d,.149,ti)
            if j<3:
                for n in range(5):
                    box(0,(n-2)*1.251,.556+j*.964,w-.49,1.17,.664,pick([paint,deck,iron,mist,steel]))
        for q in [-1,1]:
            box(q*1.33,0,3.135,.15,d,.15,paint)
            for j in [-1,0,1]:box(q*1.33,3.3*j,1.54,.17,.18,3.08,bronze)
    if t=='arm':
        b.tube((x,y,0),(x,y,.4),1.65,steel,24)
        b.tube((x,y,.4),(x,y,1.02),.92,paint,24)
        q=1 if x>60 else -1
        a=(x,y,1);c=(x+q*.81,y,2.9);e=(x-q*1.11,y,3.3)
        b.beam(a,c,.718,.722,paint);b.beam(c,e,.62,.639,paint)
        for i,j,z in [a,c,e]:b.tube((i,j-.489,z),(i,j+.489,z),.468,steel,18)
        b.tube(e,(e[0],y,2.28),.247,ivory,14)
    if t=='train':
        box(0,0,1.656,w-.55,d,2.75,steel)
        box(0,0,1.262,w,d-.32,1.61,mist)
        box(0,0,2.48,w-.17,d-.53,.927,glass)
        box(0,0,3.157,w-.25,d-.47,.452,ivory)
        box(0,0,3.399,2.94,d-.98,.207,ti)
        for q in [-1,1]:
            box(q*2.49,0,1.6,.084,d-.51,.25,paint)
            box(q*2.21,0,3.403,.15,d-.91,.125,ice)
            for j in range(-5,6):box(q*2.41,j*1.99,2.54,.156,.224,1,ivory)
        for j in range(-4,5):box(0,j*2.417,3.55,2.13,2.11,.175,mist)
b=batch('F','Bridge crane',.02)
for q in [-1,1]:
    b.box((0,-53.8+q*1.32,6.51),(50,.68,.996),paint)
    b.box((0,-53.8+q*1.32,7.06),(50,.294,.135),ti)
    for i in range(-11,12):
        b.box((i*2.,-53.8,6.88),(.193,2.3,.21),steel)
    for j in [-1,1]:
        b.tube((q*1.83,-53.8+j,4.77),(q*1.83,-53.8+j,7.01),.051,night)
b.box((0,-53.8,7.21),(5,4.26,.57),ti)
container(b,0,-53.8,2.11,5.26,3.25,2.68,paint)
finish()
# Load Menagerie visual meshes at the reference posture computed with MuJoCo.
g1=collection('00    /   Unitree G1   •   stand')
alloy=mat('G1 / metal',(.538,.56,.586),.47,.28)
polymer=mat('G1 / black',(.025,.031,.041),.33,.29)
import xml.etree.ElementTree as ET
meshfiles={m.get('name',Path(m.get('file')).stem):m.get('file') for m in ET.parse('assets/unitree_g1/g1.xml').findall('asset/mesh')}
for ob in json.loads(Path('maps/g1.json').read_text()):
    name=ob['tag'];path=Path('assets/unitree_g1/assets')/meshfiles[name]
    flat=np.fromfile(str(path),offset=84,dtype=[('n','3f'),('v','(3,3)f'),('attr','u2')])['v'].reshape(-1,3)
    vs,fs=np.unique(flat,axis=0,return_inverse=True)
    obj=raw(name,vs.tolist(),fs.reshape(-1,3).tolist(),[alloy if ob['paint']=='metal' else polymer],group=g1.name)
    obj.rotation_mode='QUATERNION';obj.rotation_quaternion=ob['q']
    obj.location=V(ob['p'])+Z*.034
    # Split sharp edges so that rounded shells shade smoothly.
    for face in obj.data.polygons:face.use_smooth=True
    obj.data.set_sharp_from_angle(angle=radians(39))
# Overview lighting and cameras
suns=[]
suns.append(light('Open top  /  sun',(-6,-3,10),(0,0,0),4.86,(1,.913,.829)))
suns[0].data.angle=radians(8)
suns.append(light('Open top  /  rim',(3,6,4),(0,0,0),2.93,(.39,.67,1)))
suns[1].data.angle=radians(12)
for k in A['rooms']:
    x,y=A['points'][k];col=(1,.446,.17) if k in ['S','F','R'] else (.51,.796,1)
    light(group(k),(x-2,y+3,13),(x,y,0),1760,col,(15,12))
light('Fault',(0,-22.5,5.3),(0,-22.5,0),477,(1,.076,.014),(8.5,.88))
light('Arrival',(71,1,6.6),(67,1,0),895,(.34,.73,1),(1.9,17.5))
light('Panorama',(0,64,7),(0,61,0),1968,(.37,.741,1),(44,5))
top=camera('01   /   Section',(81,-217,239),(1,-4,.3),ortho=211)
w,h=3000,2020
view(top,w,h)
if not draft:Path('maps/iso.json').write_text(json.dumps({k:project(top,(*p,1.6)) for k,p in A['points'].items()}))
if 'close' not in args:shoot(top,'Sector',w,h,24)
# A removable ceiling for the opening shot. Other rooms stay in cutaway.
roomgroup='11    /   Wake upper shell'
for m in (fog,deck,ti,iron,steel):
    tree=m.node_tree;noise=tree.nodes.new('ShaderNodeTexNoise')
    coords=tree.nodes.new('ShaderNodeTexCoord')
    noise.inputs['Scale'].default_value=32;noise.inputs['Detail'].default_value=3
    tree.links.new(coords.outputs['Object'],noise.inputs[0])
    bump=tree.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value=.13;bump.inputs['Distance'].default_value=.0034
    tree.links.new(noise.outputs[0],bump.inputs['Height'])
    tree.links.new(bump.outputs[0],tree.nodes['Principled BSDF'].inputs['Normal'])
b=Batch(roomgroup,'Acoustic ceiling',.038)
b.box((-61,0,8.32),(34.1,26.15,.53),night)
for i in range(8):
    xx=-75.8+i*4.25
    for q in [-1,1]:
        b.box((xx,q*8.62,7.93),(4.1,7.83,.38),ti)
        b.box((xx,q*4.2,8.037),(4.1,.941,.28),steel)
        b.box((xx,q*4.2,7.853),(3.866,.6,.12),white)
        b.box((xx,q*1.78,8.015),(4.15,2.91,.21),iron)
        for j in range(6):
            b.box((xx+1.32-j*.546,q*1.78,7.88),(.256,2.438,.14),night)
        for z,r,ma in [(5.8,.17,steel),(6.21,.13,mist),(6.5,.109,steel),(6.77,.062,ivory)]:
            b.tube((xx-2.121,q*7.82,z),(xx+2.125,q*7.82,z),r,ma,16)
        b.box((xx,q*7.94,4.51),(4.178,2.34,.59),steel)
        b.box((xx,q*7.01,4.371),(3.95,.72,.246),mist)
        b.box((xx,q*6.626,4.311),(3.73,.073,.094),ice if i!=3 else gold)
        b.box((xx,q*12.48,5.51),(4.174,1,5.226),iron)
        b.box((xx,q*9.69,5.96),(2.812,.41,4.23),deck)
        x=xx-2.035
        b.beam((x,q*6.928,4.561),(x,q*3.595,7.697),.494,.77,ti)
        b.beam((x,q*6.772,4.45),(x,q*3.371,7.571),.111,.711,mist)
        b.box((x,q*1.91,7.764),(.742,4.12,.604),ti)
        b.box((x,q*1.889,7.41),(.416,3.357,.141),steel)
for q in [-1,1]:
    x=-61+q*17
    b.box((x,0,5.37),(.44,21,5.81),night)
    for t in [-1,1]:
        b.box((x-q*.47,t*6.754,3.13),(.44,4.36,6.26),ti)
        for j in range(10):
            b.box((x-q*.76,t*6.754,.48+.584*j),(.218,3.865,.472),iron)
            b.box((x-q*.855,t*6.721,.466+.584*j),(.14,2.997,.14),night)
        b.box((x-q*.684,t*3.95,2.116),(.974,.721,4.23),mist)
        b.box((x-q*1.187,t*3.772,2.07),(.181,.172,3.779),white)
        b.beam((x-q*.68,t*3.941,4.1),(x-q*.68,t*2.62,5.271),.671,.892,mist)
        b.beam((x-q*1.18,t*3.789,3.963),(x-q*1.18,t*2.51,5.108),.129,.127,white)
        if q==-1:
            b.box((x+.52,t*1.751,2.65),(.465,3.434,5.185),iron)
            b.box((x+.83,t*1.829,2.546),(.246,2.819,4.46),ti)
            b.box((x+.993,t*1.873,2.489),(.113,2.226,3.747),iron)
            b.box((x+.811,t*.197,2.25),(.164,.151,4.19),gold)
    b.box((x-q*.68,0,5.288),(.97,5.287,.624),mist)
    b.box((x-q*1.18,0,5.085),(.161,5.025,.151),white)
    b.box((x-q*.42,0,6.386),(.841,9.428,1.393),steel)
    for j in range(-12,13):b.box((x-q*.914,j*.363,6.397),(.194,.122,1.072),ti)
b.flush()
# Individual photo fixtures are disabled in the atlas view.
def roomlight(n,p,t,power,col,size):
    o=light(n,p,t,power*(.21 if n in ['Rim','Light stripe'] else .059),col,size)
    o.users_collection[0].objects.unlink(o);collection(roomgroup).objects.link(o)
roomlight('Key',(-58.17,1.46,2.09),(-60,0,.94),1530,(.824,.914,1),(1.25,1.4))
roomlight('Face reflection',(-57.96,-.69,1.6),(-60,0,1.18),236,(.87,.933,1),(.3,.69))
roomlight('Softbox',(-56.61,-2.38,2.34),(-60,0,.8),188,(.617,.812,1),(1.93,3.17))
roomlight('Rim',(-63.36,-2.27,3.68),(-60,0,.87),1090,(1,.443,.19),(1.22,3.23))
roomlight('Light stripe',(-62.3,3.14,1.927),(-60,0,1.18),644,(.457,.754,1),(.41,3.184))
for x in (-51,-68,-74):
    roomlight('Overhead',(x,0,7.214),(x,0,0),619,(.526,.741,1),(3.94,4.56))
    for q in [-1,1]:
        roomlight('Berths',(x,q*4.58,4.39),(x,q*7.5,1.61),279,(.444,.726,1),(4.,1.45))
close=camera('02   /   Awake',(-56.39,-1.96,.65),(-60.04,.36,.718),40)
close.data.dof.use_dof=True;close.data.dof.focus_distance=4.115;close.data.dof.aperture_fstop=3.6
for sun in suns:sun.hide_render=True
for l in bpy.data.lights:
    if 'Open berth' in l.name:l.energy=17
s.view_settings.exposure=-.56
shoot(close,'Wake',2560,1440,38)
s.view_settings.exposure=0
for sun in suns:sun.hide_render=False
collection(roomgroup).hide_render=True;collection(roomgroup).hide_viewport=True
save('Sector',top,w,h)
