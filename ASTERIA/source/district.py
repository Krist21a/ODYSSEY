from patina import *
R.seed(2175)
def station(x,y,z):return V((x,y,z))
def horizontal(b,c,r,h,m,aspect=1,N=32):
    pts=roundpoly(N,r,r*aspect)
    loft(b,[[c+V((x,y,f)) for x,y in pts] for f in [-h*.5,h*.5]],m)
def spire(b,p,r,h,quality=1,flip=1,slant=0.0):
    # Deep fluted shaft encircled by flying, tapered limestone ribs.
    n=[14,24,40][quality]
    ax=pick([.46,.516,.63,.74,.92,1.09]);rot=rand(0,tau)
    nfin=pick([5,6,7,8]);phase=rot*.33
    X1=X*cos(rot)+Y*sin(rot);Y1=Y*cos(rot)-X*sin(rot);up=Z*flip
    centre=lambda l:p+up*(l*h)+X1*(l*l*h*slant)
    normal=lambda a:(cos(a)*X1+sin(a)*Y1*ax)
    def arc(z,f,d=0):
        return [centre(z)+r*f*normal(tau*i/n+d+phase) for i in range(n)]
    main=pick([shell,steel,coal,glass])
    lightstone=pick([ivory,bone,grey,bone,ivory]) if flip>0 else pick([concrete,bone,shell,steel])
    foot=pick([.18,.27,.34]);crown=rand(.78,.97)
    loft(b,[arc(z,f) for z,f in [(-.06,1.35),(.07,1.062),(foot,.833),(.637,.767),(crown,.57),(.994,.347),(1,.22)]],main)
    for z,f,height,clr in [(0,1.81,.048,concrete),(.061,1.33,.017,steel),(crown,.592,.022,trim),(.995,.318,.021,coal)]:
        loft(b,[arc(z,f),arc(z+height,f*.99)],clr)
    # Belt courses define storeys, with a different vertical rhythm on each facade.
    if quality:
        count=min(36,max(5,int(h/4.25)))
        for j in range(2,count-1):
            z=j/count
            if z>crown:break
            f=.892+.288*max(0,1-z/foot)-.199*max(0,z-.51)/.42
            if j%5==0:loft(b,[arc(z-1.23/h,f*1.013),arc(z-.079/h,f*1.017)],black)
            loft(b,[arc(z,f),arc(z+.42/h,f)],pick([steel,shell,trim,black]))
    fr=rand(.49,1.16)
    for j in range(nfin):
        a=phase+tau*j/nfin;u=normal(a);v=normal(a+pi*.5)
        pa=[]
        for l,f,width,thick in [(0,1.85,.34,.63),(.068,1.31,.34,.59),(.163,1.033,.25,.42),(.366,.921,.165,.288),(.643,.859,.137,.215),(.91,.663,.119,.213),(1.01,.203,.043,.14)]:
            pa.append((centre(l)+u*(f*r),v,u,r*width*fr,thick*r))
        rectpath(b,pa,lightstone)
        if quality==2 or (quality==1 and j%2==0):
            rectpath(b,[(c+f*d*.515,v,f,w*.39,d*.08) for c,v,f,w,d in pa],pick([grey,shell,bone,steel]))
        if quality==2:
            for sign in [-1,1]:
                rectpath(b,[(c+f*d*.28+v*w*sign*.78,v,f,w*.078,d*.82) for c,v,f,w,d in pa],lightstone)
        if quality and j%2:
            b.tube(centre(.762)+u*(r*.573),centre(1.01+rand(-.06,.087))+u*(r*.381),r*.021,shell,6)
    if quality>0:
        for j in range(3):
            ax1=rand(-.22,.22)*r;ax2=rand(-.15,.15)*r
            b.tube(centre(.986)+V((ax1,ax2,0)),centre(1.01+rand(.04,.14))+V((ax1,ax2,0)),r*rand(.006,.035),pick([steel,grey,bone]),7)
    # Pierced semicircular entry, wide galleries and buttresses at the foot
    if quality==2:
        for i in range(3):
            z=.007+.026*i
            loft(b,[arc(z,1.968-.16*i),arc(z+.006,1.952-.16*i)],pick([bone,trim,shell]))
def viaduct(b,fn,ts,B,t,style=0,hand=True):
    arr=[]
    for v in ts:
        tangent=(fn(v+.01)-fn(v-.01)).normalized()
        side=Z.cross(tangent).normalized()
        arr.append((fn(v),side,Z))
    def span(u,v,w,h,m):
        rectpath(b,[(p+d*u+k*v,d,k,w,h) for p,d,k in arr],m)
    span(0,-t*.55,B,t,concrete if not style else steel)
    span(0,.14*t,B*1.054,t*.277,bone if not style else shell)
    span(0,-t*1.114,B*.838,t*.208,coal)
    for side in (-1,1):
        span(side*B*.491,-.64*t,B*.073,.471*t,concrete if style else ivory)
        span(side*B*.526,.147*t,B*.052,.111*t,steel)
        if hand:
            for z,m in [(.247,steel),(1.026,steel),(1.31,grey)]:
                span(side*B*.486,z+t*.258,.103,.091,m)
            for p,d,k in arr:
                b.beam(p+d*side*B*.486+k*(t*.26),p+d*side*B*.486+k*(t*.26+1.36),.114,.12,steel)
        if not style:
            span(side*.934,t*.327,.23,t*.127,trim)
            span(side*(B*.511),-.15*t,.12,.128,trim)
    return arr
def pier(b,c,w,h,sz=1,d=Y):
    # T-shaped flared supports, scales to arched railway and overhead struts.
    u=d.cross(Z)
    for q in [-1,1]:
        strips=[];inlay=[]
        for i in range(11):
            t=i/10;z=w*.62*(1-sin(t*1.55));x=w*(.031+.338*(1-cos(t*1.55)))
            centre=c+u*q*x-Z*(z+w*.033);th=w*(.069-.035*t)
            vec=u*q*cos(t*1.55)-Z*sin(t*1.55)
            strips.append((centre,vec,d,th,sz*w*.179))
            inlay.append((centre+vec*(th*.31),vec,d,th*.133,sz*w*.198))
        rectpath(b,strips,bone);rectpath(b,inlay,shell)
    for wide,depth,m in [(.127,.167,concrete),(.036,.201,steel)]:
        rectpath(b,[(c-Z*z,u,d,w*width,w*depth*sz) for z,width in [(w*.62,wide),(h*.72,wide*.832),(h,wide*1.066)]],m)
    b.box(c+Z*.51,(w*.623,w*.175*sz,w*.087),concrete,(u,d,Z))
# Inner wall, with a very deep canyon cut into its near edge for transit.
b=Batch('20    /   Rolling city','Terrace retaining walls')
def bed(y):
    return 1500-math.sqrt(max(0.,1500**2-y**2))-137
def path(t,i):
    return V((426-1.52*t-.00072*t*t,149+t+41*sin(.017*t+i*.09)+i*43,-84+.000084*(149+t+i*43-270)**2+.116*(426-1.52*t-.00072*t*t)))
for i in range(10):
    for j in range(36):
        q=j*10+31;v=path(q,i)
        if v.x>v.y*.86 or v.x< -v.y*.387:continue
        dp=rand(34,61);w=rand(15,21);u=rand(14,31)
        b.box(v-Z*83,(w,dp,163),pick([concrete,coal,steel]))
        horizontal(b,v-Z*.42,w*.73,4.1,bone,1.97,16)
        if j%2:
            horizontal(b,v,w*.66,6,forest,1.982,16)
        if rr()>.42:
            spire(b,v,w*rand(.27,.6),u*rand(.41,1.421))
    if i%2:viaduct(b,lambda t:path(t,i)+V((0,-26,-2)),range(40,363,6),12.6,2.9,1,False)
b.flush()
# A stepped district on the starboard wall. Long pale galleries and colonnades.
for tier in range(5):
    b=Batch('21    /   Upper district','Terraces '+str(tier+1))
    def terrace(v):
        return V((v,161+73*tier+.00154*(v-209)**2,-72+12*tier+.167*v+(.00212+.000059*tier)*v*v))
    fn=lambda v:terrace(v)-Y*24
    viaduct(b,fn,range(-31,266,5),15.5,3.25,0,False)
    for j in range(11):
        x=-17+j*27.1
        p=terrace(x)
        if x>205 and tier<2:continue
        pier(b,fn(x)-Z*3.29,25,99)
        horizontal(b,p-Z*5,24,9,concrete,1.36)
        for q in [-1,1]:
            u=p+q*X*10
            h=rand(26,65)
            horizontal(b,u-Z*(h/2+6),13,h,coal,1.51,18)
            for n in range(7):horizontal(b,u-Z*(9+n*h/8),13.81,.82,steel,1.51,18)
        for z,r,m in [(-1.8,28.15,steel),(-.48,27.63,bone),(.31,26.901,forest if j%2 else shell)]:
            horizontal(b,p+z*Z,r,1.31,m,1.02)
        if j>4 and j%4==tier%4:
            h=rand(32,75) if j>=4 else rand(13,44)
            spire(b,p,r=rand(7.3,12.31),h=h,quality=2 if tier<2 else 1,slant=rand(-.064,.051))
        else:
            for ix in [-11,6]:
                if j<3:continue
                if j%2:spire(b,p+X*ix,rand(3.2,6.5),rand(9,23),0)
        for n in range(16):
            a=rand(3.76,5.54);p0=p+V((24*cos(a),24*sin(a),.38));h=rand(.72,4.96)
            b.tube(p0,p0+Z*h,.149,steel,5)
            horizontal(b,p0+Z*h,rand(.49,1.98),rand(.51,1.8),pick([lichen,forest]),rand(.72,1.3),7)
    soften(b.flush())
    print('Terraces',tier,flush=True)
# The tall ceremonial spires are legible even in a long shot.
b=Batch('21    /   Upper district','Twin exchange')
for x,y,z,r,h in [(125,226,15,13,89),(208,333,38,11,83),(85,292,7,8,58),(184,284,27,10,72),(51,371,6,9,28),(65,367,6,3,35),(267,486,39,14,133)]:
    p=V((x,y,z));spire(b,p,r,h,2)
    for a,R1,m in [(0,2.03,bone),(-1.93,2.14,coal),(-4.12,2.18,ivory),(-13,1.87,steel)]:
        horizontal(b,p+Z*a,r*R1,2.25,m)
    horizontal(b,p-Z*49,r*1.72,93,concrete)
soften(b.flush())
# Far arc living blocks recede into the curvature of the 1.5 km reference ring.
b=Batch('22    /   Horizon','Arcades')
for i in range(6):
    def horizon(x):
        y=437+i*57.6-24*sin(x*.014)
        return V((x,y,bed(y)+.299*x-44))
    viaduct(b,horizon,range(-225,585,10),28.7,5.1,1,False)
    for j in range(32):
        x=-200+j*24.5+rand(-3,3);p=horizon(x)
        horizontal(b,p-Z*57,rand(14,19),114,pick([coal,steel,concrete]),1.72,12)
        if x < -123:continue
        if j%3!=1:spire(b,p,rand(4,13),rand(16,61) if x>0 else rand(11,26),0)
    b.flush()
print('Horizon',flush=True)
# The underside of a suspended transfer district sweeps across the zenith.
b=Batch('23    /   Suspension','Hanging gardens')
def hanging(x,k=0):
    y=716+x*.311+.00051*x*x+53*k
    return V((x,y,221+.000332*(x-125)**2+.011*x+18*k))
for k in range(3):
    fn=lambda x:hanging(x,k)
    viaduct(b,fn,range(-531,650,12),54.7,8.6,1,False)
    for j in range(44):
        x=-475+24.9*j;p=fn(x)
        if p.z>p.y*.49+90 or p.x>p.y*.83:continue
        b.box(p+Z*21,(28,65,44),pick([concrete,steel,coal]))
        b.box(p-Z*4,(23.5,52,9),pick([shell,steel,coal]))
        for f in [1,-1]:
            j0=p+Y*f*15+V((rand(-7,7),0,-8.5));h=rand(1.9,48)
            if j in (9,14,21,31,33,39):h*=1.8
            spire(b,j0,rand(5.8,13.4),h,1 if k==0 else 0,-1,.031*x/200)
        for i in range(3):
            j0=p+V((rand(-12,12),-29,rand(2,15)))
            b.box(j0,(rand(3,9),rand(4,12),rand(9,21)),pick([concrete,steel,grey,black]))
            b.box(j0-Y*6,(8,3,2),steel)
    b.flush()
# Two truss chord projections carry the crescent.
for i in [0,1,2]:
    def link(x):return hanging(x)-Y*(35+i*4)+Z*(26+i*7.9)
    ts=range(-512,625,16)
    tracks(b,[link(x) for x in ts],5.41,3.5,shell if i==1 else concrete)
    for j,x in enumerate(ts):
        b.beam(link(x)-Z*8,link(x+16)+Z*7,2.1,2.1,steel)
b.flush()
# Gooseneck viaduct, damaged between the expansion joints.
b=Batch('24    /   Viaduct','Rail deck',.043)
def rail(x):return V((x,111+.201*x+.0021*x*x,7.39-.058*x+.000229*x*x))
for a,c in [(-183,-21),(-9,206)]:
    table=viaduct(b,rail,[mix(a,c,i/math.ceil((c-a)/1.62)) for i in range(math.ceil((c-a)/1.62)+1)],6.12,1.693)
    for j,(p,d,z) in enumerate(table):
        f=d.cross(z)
        b.box(p+Z*.521,(.408,3.76,.13),coal,(f,d,z))
        if j%3==0:
            b.box(p-Z*.84,(.42,6.815,1.99),steel,(f,d,z))
            for t in (-1,1):
                b.box(p+3.39*t*d-Z*.67,(.171,.317,1.436),trim,(f,d,z))
for x in (-168,-139,-115,-90,-58,-30,0,30,60,89,118,147,176,201):
    d=(rail(x+1)-rail(x)).normalized()
    pier(b,rail(x)-Z*1.83,24.13,103,1.09,Z.cross(d).normalized())
b.flush()
b=Batch('24    /   Viaduct','Delamination and rail ends')
cables=[]
for start,q in [(-21,1),(-9,-1)]:
    p=rail(start);x=(rail(start+1)-p).normalized()
    for j in range(27):
        c=p+V((0,rand(-3.3,3.3),rand(-1.91,.31)))
        l=rand(.07,3.39);v=c+x*q*l-Z*rand(.16,2.9)
        b.beam(c,v,rand(.081,.426),rand(.06,.227),pick([concrete,steel,bone,coal]))
        if j%3==0:
            r=v+V((q*rand(.1,1.9),rand(-1,1),-rand(.38,4.61)))
            cables.append([c,v,(v+r)*.5+X*q*.19,r])
    for i in [-1,1]:
        c=p+V((0,.953*i,.7))
        tracks(b,[c+x*q*4.19*t-Z*1.65*t*t for t in [n/10 for n in range(11)]],.18,.15,steel)
for j in range(3):
    l=rand(5.8,13.4);a=rail(-21)+Y*(j-1)*1.71;c=rail(-9)+Y*(j-1)*1.62
    cables.append([mix(a,c,i/25)-Z*(1+sin(pi*i/25)*l) for i in range(26)])
curve('24    /   Viaduct','Hanging reinforcement',cables,.046,steel)
# The last tram did not clear the gap.
for idx in range(3):
    x=-37.8-idx*10.55;c=rail(x)+Z*.893
    f=(rail(x+1)-rail(x)).normalized();u=Z.cross(f).normalized();v=f.cross(u)
    def car(a,y,z,l,w,h,m):
        b.box(c+f*a+u*y+v*z,(l,w,h),m,(f,u,v))
    def shellpanel(l,w,h,z,ma):
        shape=roundpoly(28,w*.5,h*.5,0,.494)
        loft(b,[[c+u*y*scale+v*(z+zp*scale)+f*ds*l for y,zp in shape] for ds,scale in [(-.5,.783),(-.46,.956),(-.34,1),(.33,1),(.472,.953),(.5,.812)]],ma)
    shellpanel(10.39,3.32,3,1.63,bone);shellpanel(10.44,3.39,1.33,1.931,black)
    car(0,0,.122,9.71,2.87,.64,steel)
    for side in [-1,1]:
        car(0,side*1.588,1.13,9.45,.179,.232,brass)
        for j in range(7):
            car((j-3)*1.398,side*1.61,1.93,.139,.174,1.43,grey)
        car(0,side*1.64,.69,8.76,.134,.13,coal)
    car(0,0,3.145,6.67,1.81,.26,shell)
    for j in range(8):car((j-3.5)*.68,0,3.27,.426,1.45,.15,steel)
    for side in [-1,1]:
        car(side*2.7,0,0,1.64,2.682,.41,coal)
        for j in [-1,1]:
            v0=c+f*(side*2.71+j*.67)
            b.tube(v0-u*1.268,v0+u*1.268,.369,black,12)
b.flush()
print('Transit',flush=True)
# Dark bands and expansion seams give the residential ribbons a human storey height.
b=Batch('25    /   Galleria','Orbital tram terraces')
R.seed(7109)
for n in range(3):
    def arbor(t):
        x=t
        y=256+n*61+.00173*(x-82)**2-.236*x
        z=-24.3+n*9.2+.005*(x+5)**2-.198*x
        return V((x,y,z))
    viaduct(b,arbor,range(-18,156,3),9.6,2.21,0,False)
    for x in range(-16,154,19):
        p=arbor(x)
        pier(b,p-2.17*Z,18,47)
        for q in [-1,1]:
            p0=p+X*5*q-Y*5
            b.tube(p0,p0+3.91*Z,.12,concrete)
            b.tube(p0+4*Z,p0+4.15*Z,.391,shell,6)
        for u in range(3):
            off=rand(-7,7)
            h=rand(.4,2.17)
            z0=arbor(x+off)+V((0,-3.34,.67))
            horizontal(b,z0,rand(.39,2.52),h,pick([forest,lichen]),.93,7)
    for d in [-4.4,4.5]:
        tracks(b,[arbor(j)+Y*d+Z*1.43 for j in range(-18,156,2)],.143,.118,steel)
        tracks(b,[arbor(j)+Y*d+Z*1.85 for j in range(-18,172,2)],.13,.122,grey)
b.flush()
# Descending private gardens, discoloured concrete and narrow continuous glazing.
b=Batch('25    /   Galleria','Crescent mansions')
for xx,yy,zz,count,r in [(146,207,17,10,21),(107,261,11,8,18),(121,242,-2,7,15),(64,348,1,9,22),(232,359,45,16,32),(76,352,-21,6,14),(103,368,31,7,20),(135,308,32,9,21)]:
    for j in range(count):
        z=zz-j*4.02;c=V((xx+.177*j,yy-j*2.02,z))
        rad=r*(.96+.08*sin(j*.83))
        for w,h,f,m in [(0,4.02,.901,black),(.72,1.17,.923,glass),(1.63,.55,1.179,bone),(1.16,.32,1.14,steel),(-1.07,.53,1.031,shell)]:
            horizontal(b,c+Z*w,rad*f,h,m,.745,32)
        for k in range(13):
            a=3.05+k*.252;d=V((cos(a),sin(a)*.745,0));p=c+d*rad*.951
            b.tube(p-Z*2.92,p+Z*1.45,.196,grey,6)
            p1=c+d*rad*1.108+Z*2.06
            if rr()<.31:horizontal(b,p1,rand(.4,2.1),rand(.44,1.83),pick([lichen,forest]),.73,8)
            if k%4==0:
                b.tube(p1-Z*.03,p1+Z*.689,.089,steel)
    horizontal(b,V((xx,yy,zz+2.01)),r*.879,1.489,forest,.78)
    for i in range(16):
        p=V((xx+rand(-.87,.87)*r,yy+rand(-.366,.366)*r,zz+1.887))
        l=rand(.88,4.6)
        b.tube(p,p+Z*l,.143,umber,6)
        for k in range(5):
            horizontal(b,p+V((rand(-.95,.95),rand(-.95,.95),l+rand(-.496,.708))),rand(.62,1.768),rand(.62,1.714),pick([forest,lichen]),.917,8)
b.flush()
# Sunlit refuge and spine-road guiding the eye up the inner wall.
b=Batch('25    /   Galleria','Hillside relay')
for i in range(3):
    def route(v):
        return V((v-63,435+i*34-58*sin(.016*v),-23+i*8+.255*v+.000867*v*v))
    viaduct(b,route,range(-30,405,7),14,3.1,0,False)
    for v in range(-30,357,23):
        p=route(v)
        pier(b,p-Z*3.378,19.82,73)
        for k in [-1,1]:
            q=p+X*5*k+Y*12
            b.tube(q-Z*22,q+Z*rand(2,7),7.1,bone,16)
        if i==1 and 28<v<132:spire(b,p,rand(3,9),rand(9,43),1)
b.flush()
# Broken utility bundles along the shadowed underside. Several hang well below the common datum.
b=Batch('23    /   Suspension','Power droppers')
for j in range(137):
    x=-305+j*5.3
    p=hanging(x)-Y*rand(17,31)-Z*3
    h=rand(21,74)*(1.39 if j%13==0 else 1.)
    a=rand(1.32,4.31)
    for d,f,m in [(0,.761,steel),(.77,.633,black),(.88,.401,trim),(.924,.539,steel)]:
        u=p-Z*h*d;l=1-d if not d else (.112 if d<.9 else .076)
        b.tube(u,u-Z*l*h,a*f,m,8)
    if j%2:
        b.tube(p-Z*h*.9,p-Z*(h+rand(8,24)),.34,metal,6)
    if j%4==1:
        for n in range(4):
            b.box(p-Y*1.98-Z*(.62*h+n*1.54),(a*2.33,3.25,.571),concrete)
for f in range(10):
    tracks(b,[hanging(x)+V((0,-28-1.77*f,3.66*f-9.2)) for x in range(-310,424,9)],2.4,1.45,pick([bone,coal,grey,black]))
b.flush()
print('Galleria',flush=True)
# Domed winter garden on the flooded edge of the quay. Missing panes expose the ribs.
b=Batch('26    /   Conservatory','Spherical garden')
origin=V((112,170,-5.4));radius=21.6
def pane(a,v,r=radius):return origin+r*V((cos(v)*cos(a),cos(v)*sin(a),sin(v)*.94))
for i in range(38):
    a=tau*i/38
    for j in range(10):
        v=j*pi/20
        a1=a+tau/38;v1=v+pi/20
        if rr()>.31:
            b.add([pane(a,v),pane(a1,v),pane(a1,v1),pane(a,v1)],[(0,1,2,3)],pick([glass,glass,glass,coal,black,shell]))
        b.beam(pane(a,v),pane(a,v1),.21 if i%3 else .53,.246,bone if i%3==0 else steel)
        b.beam(pane(a,v),pane(a1,v),.161,.181,steel)
        if j%3==0:b.beam(pane(a,v),pane(a1,v1),.085,.087,steel)
for z,r,f,m in [(0,21.41,2,concrete),(-1.2,22,1,steel),(-2.1,22.8,1.65,bone),(-24,21,43,coal),(-5.31,22,.86,trim),(-8.31,22,1,concrete)]:
    horizontal(b,origin+Z*z,r,f,m,1,48)
for i in range(126):
    a=rand(0,tau);p=origin+V((cos(a),sin(a),-.034))*rand(8,21.481)
    h=rand(2,14)*(.3 if p.y<169 else 1.)
    b.tube(p,p+Z*h,.16,steel,7)
    for j in range(5):
        q=p+V((rand(-.75,.75),rand(-.75,.75),rand(.5,1.14)*h))
        horizontal(b,q,rand(.425,1.723),rand(.623,1.32),pick([forest,lichen,forest]),1,7)
b.flush()
# Weather screens and actual hanging service lines bridge gaps between monumental structural ribs.
b=Batch('25    /   Galleria','Exterior servicing')
for x,y,z,r,h in [(125,226,15,13,89),(85,292,7,8,58),(184,284,27,10,72),(51,371,6,9,28),(208,333,38,11,83)]:
    c=V((x,y,z))
    for j in range(12):
        p=c+V((rand(-.19,.19),rand(-.19,.19),0))*r+Z*h*.819
        b.tube(p,p+Z*(h*rand(.18,.326)),rand(.08,.22),pick([grey,shell,steel]),6)
    for j in range(27):
        a=tau*j/27;p=c+V((cos(a),sin(a),0))*r*rand(1.51,1.91)
        for t in range(6):
            horizontal(b,p+Z*rand(0,3)+V((rand(-1,1),rand(-1,1),0)),rand(.29,1.12),rand(.372,1.432),pick([forest,lichen,forest]),.8,6)
        b.tube(p-Z*1.76,p+Z*3.4,.119,concrete,6)
    for i in range(24):
        a=tau*i/24;p=V((cos(a),sin(a),0))*r*1.727+c
        b.tube(p-Z*17,p-Z*3.14,.58,steel)
for n in range(4):
    # A second, softer ridge seen under the hanging district
    y=514+52*n
    fn=lambda x:V((x,y-27*cos(.007*x),.227*x+5+.0015*(x-23)**2+12*n-25))
    for j in range(22):
        x=5+13*j
        p=fn(x)
        horizontal(b,p-Z*42,8.6,86,concrete,1.32,18)
        if j%3!=1:
            spire(b,p,rand(2.11,4.38),rand(10,26),0)
    viaduct(b,fn,range(0,298,7),12.1,2.13,0,False)
    for j in range(4):tracks(b,[fn(x)-Y*8-Z*(10+j*4) for x in range(0,294,6)],1.36,1.23,coal)
b.flush()
print('Spine complete',flush=True)
