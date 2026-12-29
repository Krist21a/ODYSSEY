"""The inside of the pressure window. Broken masonry, seats, one scarf and traces of twelve damp winters."""
from patina import *
R.seed(76231)
# Concrete floor, warped individual slabs and irregular waterline.
stage='04    /   Long window'
b=Batch(stage,'Expansion joints',.005)
b.box((0,3,-.176),(33,21.84,.31),rubber)
for i in range(-6,6):
    for j in range(-1,9):
        x=i*1.94+.31;y=j*1.518+.052;w=1.933;d=1.509
        t=rand(-.0029,-.00025)
        b.slab([(x,y),(x+w-.021,y),(x+w,y+.024),(x+w,y+d),(x+.028,y+d),(x,y+d-.012)],t,.095,water)
for y in [12.28,12.64,13.52]:
    b.box((0,y,-.004),(22,.118,.032),dark)
    for j in range(-60,60):
        b.box((.165*j,y,.019),(.132,.078,.024),metal)
for y in [11.87,11.781,4.93]:
    for j in range(-18,18):
        if rr()<.18:continue
        b.box((.619*j,y,.001),(.606 if y>11.8 else .297,.021 if y<11.8 else .059,.004),pick([ochre,umber,dark]))
b.flush()
# A single subtly distorted reflecting film. A noisy mask exposes the substrate.
puddle=mat('Residual water',(.046,.061,.074),.721,.055)
ns=Nodes(puddle);pn=ns.n['Principled BSDF'];pt=ns.node('NewGeometry').outputs['Position']
big=ns.noise(pt,.813,7,.537);small=ns.noise(pt,28,4,.459)
wobble=ns.node('Bump');wobble.inputs['Strength'].default_value=.103;wobble.inputs['Distance'].default_value=.0028
ns.plug(ns.color(small,big,.477),wobble.inputs['Height']);ns.plug(wobble.outputs[0],pn.inputs['Normal'])
ns.plug(ns.ramp(big,[(.37,.135),(.461,.081),(.56,.019),(.67,.032)]),pn.inputs['Roughness'])
pn.inputs['Base Color'].default_value=(.56,.648,.683,1);pn.inputs['Metallic'].default_value=.937
pn.inputs['Coat Weight'].default_value=.6;pn.inputs['Coat Roughness'].default_value=.033
flood=ns.node('MixShader');see=ns.node('BsdfTransparent')
weight=ns.ramp(ns.color(big,small,.085),[(.424,0),(.458,.146),(.528,.68),(.7,.861)])
ns.plug(weight,flood.inputs[0]);ns.plug(see.outputs[0],flood.inputs[1]);ns.plug(pn.outputs[0],flood.inputs[2])
ns.plug(flood.outputs[0],ns.n['Material Output'].inputs[0])
b=Batch(stage,'Rain puddles')
b.add([(-10,0,.0012),(10,0,.0012),(10,13.1,.0012),(-10,13.1,.0012)],[(0,1,2,3)],puddle)
b.flush()
# Tiny lifted edges and tapered floor fractures. A few crumbling expansion joints.
b=Batch(stage,'Crazing')
def crack(p,a,l,w,steps=17,level=0):
    q=p
    for j in range(steps):
        a+=rand(-.52,.52);f=V((cos(a),sin(a),0));u=V((-f.y,f.x,0))
        t=q+f*l*rand(.3,1.5)/steps
        b.add([q-u*w,t-u*w*.9,t+u*w*.85,q+u*w],[(0,1,2,3)],rubber if j%4 else cork)
        w*=.935
        if not level and rr()<.29:crack(q,a+pick([-1,1])*rand(.55,1.05),l*.27,w*.66,8,1)
        q=t
for j in range(51):
    crack(V((rand(-8,8),rand(3,13),.0021)),rand(0,tau),rand(.26,1.53),rand(.002,.018))
b.flush()
# Double-flanged reveal curved into a broad panoramic opening, daylight from beyond.
b=Batch(stage,'Pressure window | reveal',.014)
for z,w,d,m in [(.034,.097,.719,dark),(.085,.063,.406,chalk),(.128,.055,.373,metal),(.172,.038,.275,dark),(.191,.019,.143,metal)]:
    b.box((0,13.38,z),(25,d,w),m)
for j in range(-21,22):
    b.box((j*.475,13.237,.093),(.068,.412,.154),umber)
    for k in [-1,1]:
        b.tube((j*.475+.016*k,13.025,.083),(j*.475+.016*k,12.995,.083),.011,metal,8)
for i in [-1,1]:
    profile=[]
    for j in range(15):
        a=pi*.5*j/14
        x=i*(7.694+1.36*sin(a));z=.164+1.67*(1-cos(a))
        profile.append((V((x,13.28,z)),V((i*sin(a),0,-cos(a)))))
    for j in range(1,14):
        a=j*pi*.5/13
        x=i*(9.054-2.37*(1-cos(a)));z=1.834+5.987*sin(a)
        profile.append((V((x,13.28,z)),V((i*cos(a),0,sin(a)))))
    profile.append((V((0,13.28,7.821)),Z))
    for u,off,w,d,ma in [(.674,.16,1.31,1.14,chalk),(.244,-.486,.284,.169,metal),(.034,-.416,.169,.046,umber),(.017,-.172,.11,.483,dark),(.017,.271,.102,.316,metal),(.756,-.598,.638,.254,chalk),(.916,-.841,.094,.421,metal)]:
        rectpath(b,[(p+dy*u+off*Y,dy,Y,w,d) for p,dy in profile],ma)
    for j,(p,dy) in enumerate(profile):
        if j%4==2:
            b.box(p+dy*.298-Y*.51,(.531,.139,.062),umber,(dy,Y,dy.cross(Y)))
    b.box((10.72*i,13.09,4.05),(2.18,.989,8.4),dark)
    b.box((11.51*i,5,4),(3.2,16.4,8),dark)
    # The cantilevered overhead support is broad at the sides.
    rectpath(b,[(V((i*x,y,z)),X,Z,w,h) for x,y,z,w,h in [(9.64,13.04,2.2,1.09,4.39),(8.961,11.36,4.69,1.36,3.68),(7.858,8.14,6.035,1.59,2.35),(7.316,4.33,6.14,1.61,2.12)]],dark)
b.box((0,3.5,8.851),(27,21,1.557),dark)
b.box((0,-4,3.8),(25,.42,8),dark)
b.flush()
# Machined seat shells. The sloping line of the vacant waiting bench points to the train.
seatgroup='05    /   Waiting area'
U=V((.86,-.5131,0)).normalized();D=Z.cross(U)
C=V((3.349,5.969,0))
def xyz(x,y,z):return C+U*x+D*y+Z*z
def profile_point(a,offset=0):return xyz(offset,*a)
b=Batch(seatgroup,'Mounts and rails',.008)
def bar(x,y,z,w,d,h,m):b.box(xyz(x,y,z),(w,d,h),m,(U,D,Z))
bar(-.33,.021,.301,4.01,.157,.105,dark)
bar(-.33,.02,.221,3.998,.091,.086,umber)
for f in [-2.01,-1.037,.374,1.354]:
    bar(f,0,.184,.099,.183,.344,metal)
    bar(f,.038,.032,.156,.647,.056,dark)
    for j in [-.18,.243]:b.tube(xyz(f,j,.052),xyz(f,j,.073),.02,umber,8)
outline=[(-.308,.351),(-.323,.403),(-.321,.431),(-.307,.454),(-.284,.46),(-.198,.451),(-.042,.433),(.143,.423),(.199,.427),(.234,.439),(.251,.464),(.257,.5),(.267,.597),(.309,.801),(.345,.939),(.356,.975),(.368,.992),(.39,1.001),(.421,.993),(.433,.973),(.43,.935),(.419,.899)]
for i in range(-3,3):
    x=i*.666
    bar(x,0,.369,.348,.381,.077,umber)
    for sign in [-1,1]:
        off=x+sign*.262
        b.beam(xyz(off,-.218,.394),xyz(off,.231,.379),.044,.068,metal)
        b.beam(xyz(off,.221,.38),xyz(off,.39,.944),.044,.05,metal)
    for j in range(3):bar(x,-.23+j*.17,.418,.54,.015,.026,dark)
    for j in [0,1]:b.tube(xyz(x-.276,.306+.053*j,.567+.252*j),xyz(x+.276,.306+.053*j,.567+.252*j),.023,dark,12)
b.flush()
b=Batch(seatgroup,'Six empty seats')
rims=[];arms=[]
for i in range(-3,3):
    x=i*.666
    for q in [-1,1]:
        rims.append([xyz(x+q*.273,y,z) for y,z in outline])
    loft(b,[[xyz(x+.544*(j/15-.5),y,z+.016*(abs(j/15-.5)*2)**2) for j in range(16)] for y,z in outline],lacquer,False,False)
    # Actual screws and perforations
    for sign in [-1,1]:
        for y,z in [(.274,.582),(.317,.799)]:
            b.tube(xyz(x+sign*.212,y-.007,z),xyz(x+sign*.212,y-.023,z),.01,umber,9)
    for j in range(11):
        for s1 in range(12):
            z=.618+.0196*s1
            y=.267+(z-.597)*.208-.0041
            p=xyz(x+.033*(j-5),y,z)
            b.add([p-U*.008-Z*.003,p+U*.008-Z*.003,p+U*.008+Z*.003,p-U*.008+Z*.003],[(0,1,2,3)],dark)
    if i in (-3,-1,2):
        points=[(-.198,.354),(-.198,.588),(-.188,.62),(-.167,.643),(-.137,.655),(.131,.655),(.195,.65),(.22,.62),(.236,.55),(.232,.421)]
        arms.append([xyz(x-.31,y,z) for y,z in points])
curve(seatgroup,'Worn edges',rims,.0149,umber,2)
curve(seatgroup,'Arm rests',arms,.0198,metal,3)
o=b.flush();th=o.modifiers.new('Shell thickness','SOLIDIFY');th.thickness=.008
soften(o)
# A frayed wool scarf. Cross-grain folds and a lopsided hanging end with individual loose threads.
b=Batch(seatgroup,'A scarf left behind')
p0=[(.443,.725),(.458,.926),(.446,.996),(.427,1.019),(.401,1.027),(.369,1.019),(.349,1.001),(.309,.89),(.266,.712),(.219,.557),(.174,.491),(.117,.467),(-.026,.463),(-.219,.483),(-.292,.488),(-.337,.467),(-.359,.422),(-.351,.328),(-.345,.212),(-.333,.117)]
def cat(p,t):
    i=min(int(t),len(p)-2)
    a,b,c,d=[p[max(0,min(len(p)-1,n))] for n in [i-1,i,i+1,i+2]]
    u=t-i
    return .5*(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u*u+(-a+3*b-3*c+d)*u**3)
path=[V((0,y,z)) for y,z in p0]
rows=[]
for j in range(148):
    t=(len(path)-1)*j/147
    gg=cat(path,t)
    tangent=(cat(path,min(len(path)-1,t+.02))-cat(path,max(0,t-.02))).normalized()
    v=V((0,tangent.z,-tangent.y))
    row=[]
    for i in range(54):
        k=i/53
        u=.364*(k-.5)+.047*sin(t*.283)+.036*sin(2*k+.52*t)
        f=.024+.0081*cos(k*33+.28*t)+.015*sin(k*18-.341*t)+.0037*sin(k*71+t*.467)+.0042*sin(t*1.593+k*11)
        point=gg+V((u,0,0))+f*v
        row.append(xyz(point.x,point.y,point.z+.032*(k-.57)*max(0,t-17)))
    rows.append(row)
loft(b,rows,linen,False,False)
o=b.flush();soften(o)
mod=o.modifiers.new('Wool thickness','SOLIDIFY');mod.thickness=.0041
fringe=[]
for j,p in enumerate(rows[-1]):
    h=rand(.047,.098)
    fringe.append([p+U*(.005*sin(j*.513+2.67*k))+.008*D*sin(k*1.82+j)-Z*(k*h/6) for k in range(7)])
curve(seatgroup,'Loose ends',fringe,.00191,fiber,1)
# Loose transit schedules, a few bent commuters' passes. The ink is illegible.
cinders='06    /   Weather'
ink=mat('Faded toner',(.139,.129,.102),.0,.929)
b=Batch(cinders,'Timetables')
for ii in range(22):
    if ii<6:
        x=[.915,.772,1.71,1.192,1.31,2.37][ii];y=[5.07,5.9,5.313,6.52,5.878,6.76][ii]
    else:x=rand(-6,6);y=rand(5.4,12.7)
    if x<-.2 and x>-4.45:continue
    z=rand(.003,.012);a=rand(-1,1)
    w=pick([.093,.218,.178,.24]);d=rand(1.14,1.42)*w
    u=V((cos(a),sin(a),0));v=V((-sin(a),cos(a),0))
    def page(t,f):return V((x,y,z))+u*t*w+v*d*f+Z*(.0015*(1+cos(t*9+f*12))+.021*(max(0,f-.34)*6.)**2+.011*(max(0,t-.31)*5.)**3)
    loft(b,[[page(j/11-.5,k/12-.5) for j in range(12)] for k in range(13)],old,False,False)
    for j in range(12):
        lineheight=.014 if j!=11 else .047
        t=-.37+j*.051
        loft(b,[[page(k*.061-.386,t+ld)+Z*.0008 for k in range(10 if j%3==0 else 13)] for ld in [0,lineheight]],ink,False,False)
b.flush()
# A few flakes of cement, rust and dark leaf litter collect at the water's edge.
olive=mat('Young leaves',(.108,.177,.049),.051,.614)
fir=mat('Leaves in shade',(.034,.073,.024),.016,.736)
straw=mat('Autumn',(.39,.253,.061),.073,.694)
green=mat('Ivy',(.076,.116,.024),.036,.484)
b=Batch(cinders,'Loose fragments')
def fragment(b,r,m,centre):
    n=R.randint(3,7)
    ps=[V((x,y,0)) for x,y in roundpoly(n,r,r*rand(.28,.891),rand(0,tau))]
    h=rand(.072,.617)
    loft(b,[[centre+p for p in ps],[centre+p*rand(.51,.89)+Z*r*h*rand(.566,1.347) for p in ps]],m)
for i in range(2460):
    if i<1112:
        x=rand(-9,9);y=rand(11.884,13.33)
    elif i<1962:
        j=pick([0,1,2,3,4,5]);x=R.gauss([-5.2,-3.3,2.49,.6,1.2,4.6][j],.38);y=R.gauss([8.45,5.91,5.51,7.26,9.61,8.78][j],.13)
    else:
        x=rand(-8,8);y=rand(4,12)
    r=.003+rr()**5*.048
    fragment(b,r,pick([cork,dark,metal,umber,old,umber]),V((x,y,.003)))
b.flush()
def leaf(b,c,delta,w,mat0):
    v=V((delta.y,-delta.x,0)).normalized()*w
    p=delta*.255+c;h=V((0,0,w*.427))
    b.add([c,p+v,p+h,p-v,c+.681*delta+v*.861,c+.681*delta+h,c+.681*delta-v*.861,c+delta],
        [(0,1,2),(0,2,3),(1,4,5,2),(2,5,6,3),(4,7,5),(5,7,6)],mat0)
b=Batch(cinders,'Oxalis and wild grass')
for i in range(930):
    x=rand(-8,8);y=rand(4,13);a=rand(0,tau)
    p=V((x,y,.005));f=V((cos(a),sin(a),.035))
    leaf(b,p,f*rand(.041,.18),rand(.01,.039),pick([cork,straw,cork,umber,green]))
for j in range(95):
    if j<58:
        centre=V((rand(-8.85,8.85),rand(12.6,13.32),.013))
    else:
        centre=V((pick([-4.8,-3.59,.32,2.253,4.198])+rand(-.2,.2),rand(4.71,12),.0))
    if abs(centre.x+4)<.89 and centre.y<11:continue
    scale=rand(.016,.156)
    if centre.y>12.1:scale*=1.66
    for i in range(24):
        a=rand(0,tau)
        v=V((cos(a),sin(a),0));p=centre+v*rand(.012,.128);k=Z.cross(v)*rand(.0016,.011)
        delta=v*scale*rand(.28,1.61)+Z*scale*rand(.37,2.04);p1=p+delta*.44+Z*scale*.34
        b.add([p-k,p+k,p1+k,p1-k,p+delta],[(0,1,2,3),(3,2,4)],pick([straw,olive,green,fir,green]))
        if i%4==0:leaf(b,p1,v*scale*.631-Z*scale*rand(-.48,.57),scale*.139,pick([olive,green,fir]))
b.flush()
# Ivy catches in weather strips and sends long streamers down in front of the glazing.
b=Batch(cinders,'Window creepers')
lines=[]
for ix in range(83):
    q=pick([-1,1]);x0=rand(6.47,9.63)*q
    z0=7.71-max(0,abs(x0)-7)**1.28*.61
    u=V((x0,rand(12.64,13.01),z0))
    st=R.randint(16,48);delta=rand(.039,.106)
    v=V((rand(-.09,.09),0,0))
    line=[]
    for i in range(st):
        a=ix+i*.37;v=v*.819+V((rand(-.016,.016),rand(-.013,.013),0))
        u=u+V((.011*cos(a),.008*sin(a),-delta))+v
        line.append(u)
        if rr()<.117:continue
        v0=rand(0,tau);r=rand(.056,.172)
        f=V((cos(v0),sin(v0),rand(-.996,.216))).normalized()
        leaf(b,u,f*r,rand(.186,.459)*r,pick([olive,fir,green,fir,green,straw]))
    lines.append(line)
curve(cinders,'Ivy stems',lines,.0062,fir,1)
# Clumps at the foot of the arch.
for j in range(57):
    a=V((pick([-1,1])*rand(7.99,9.5),rand(12.296,13.77),.12))
    v=V((rand(-.5,.5),rand(-.5,.5),1)).normalized()
    for k in range(R.randint(6,16)):
        q=a+v*.074;b.beam(a,q,.012,.012,fir)
        a=q
        for n in [-1,1]:
            leaf(b,q,V((n*rand(.067,.314),rand(-.146,.146),rand(-.101,.08))),rand(.024,.066),pick([fir,olive,green,green]))
b.flush()
# The broken rail carries its own thin band of escaped habitat foliage.
b=Batch(cinders,'Rail garden')
cables=[]
for j in range(176):
    x=rand(-85,65)
    if -21<x<-9:continue
    c=V((x,107.49+.201*x+.0021*x*x,7.57-.058*x+.000229*x*x))
    length=.518+rr()**3*5.1
    if abs(x+48)<8:length*=1.42
    path=[c]
    for k in range(11):
        c+=V((rand(-.121,.121),rand(-.081,.075),-.081*length))
        path.append(c)
        if rr()<.29:continue
        for a in [-1,1]:
            leaf(b,c,V((rand(.11,.35)*a,rand(-.17,.17),rand(-.31,.12))),rand(.033,.154),pick([lichen,forest]))
    cables.append(path)
curve(cinders,'Dangling stems',cables,.022,forest,0)
b.flush()
print('Concourse',flush=True)
