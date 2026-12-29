"""The twelve silent years. Materials, atmosphere and geometry helpers, in metres."""
from kit import *
from functools import lru_cache
R=random.Random(120587);rand=R.uniform;pick=R.choice;rr=R.random
def mix(a,b,u):return a*(1-u)+b*u
def tint(c,f):return tuple(v*f for v in c)
A=(.27,.41,.52);H=(.45,.594,.662)
class Nodes:
    def __init__(self,mat,reset=False):
        mat.use_nodes=True;self.tree=mat.node_tree
        self.n=self.tree.nodes;self.links=self.tree.links
        if reset:self.n.clear()
        self.index=-1;self.nrow=0
    def node(self,kind):
        self.index+=1
        item=self.n.new('ShaderNode'+kind)
        item.location=(-2060+202*(self.index%10),-530*(self.index//10))
        return item
    def plug(self,a,b):
        if isinstance(a,bpy.types.NodeSocket):self.links.new(a,b)
        elif isinstance(a,(list,tuple)) and b.type=='RGBA':b.default_value=(*a,1.) if len(a)==3 else a
        else:b.default_value=a
    def calc(self,op,a,b,clamp=False):
        n=self.node('Math');n.operation=op;self.plug(a,n.inputs[0]);self.plug(b,n.inputs[1]);n.use_clamp=clamp
        return n.outputs[0]
    def mapping(self,p,dims):
        n=self.node('VectorMath');n.operation='MULTIPLY';self.plug(p,n.inputs[0]);self.plug(dims,n.inputs[1]);return n.outputs[0]
    def noise(self,vec,scale=1,detail=5,distor=.18):
        n=self.node('TexNoise')
        self.plug(vec,n.inputs[0]);n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=detail
        n.inputs['Roughness'].default_value=.674;n.inputs['Distortion'].default_value=distor
        return n.outputs[0]
    def ramp(self,fac,pts,style='LINEAR'):
        k=self.node('ValToRGB');r=k.color_ramp;r.interpolation=style;r.elements.remove(r.elements[1])
        for i,(t,col) in enumerate(pts):
            e=r.elements.new(t) if i else r.elements[0];e.position=t
            e.color=(*(col if isinstance(col,tuple) else (col,col,col)),1.)
        self.plug(fac,k.inputs[0]);return k.outputs[0]
    def color(self,a,b,w,mode='MIX'):
        n=self.node('MixRGB');n.blend_type=mode;self.plug(w,n.inputs[0]);self.plug(a,n.inputs[1]);self.plug(b,n.inputs[2]);return n.outputs[0]
    def out(self,c,energy=1):
        e=self.node('Emission');self.plug(c,e.inputs[0]);self.plug(energy,e.inputs[1]);return e.outputs[0]
    def vector(self,v):
        n=self.node('SeparateXYZ');self.plug(v,n.inputs[0]);return n.outputs
def depth_shader(m):
    """Approximate extinction inside the habitat; increase humidity below the pedestrian deck."""
    n=Nodes(m);n.index=19
    p=n.node('NewGeometry').outputs['Position']
    dist=n.node('CameraData').outputs['View Distance']
    z=n.vector(p)[2]
    haze=n.calc('MULTIPLY',n.calc('MAXIMUM',n.calc('SUBTRACT',dist,36),0),.00085)
    layer=n.calc('SUBTRACT',.061,n.calc('MULTIPLY',z,.0128),True)
    tex=n.noise(n.mapping(p,(.007,.012,.042)),1,4)
    valley=n.calc('MULTIPLY',n.calc('MULTIPLY',layer,n.calc('MULTIPLY',tex,2.74)),n.calc('MULTIPLY',dist,.006,True))
    fog=n.calc('SUBTRACT',1,n.calc('POWER',.367879,n.calc('ADD',haze,valley)))
    daylight=n.calc('ADD',.58,n.calc('MULTIPLY',tex,.63))
    sky=n.color((.194,.286,.351),(.51,.624,.668),n.calc('MULTIPLY',layer,.68))
    emit=n.out(sky,daylight)
    k=n.node('MixShader');n.plug(fog,k.inputs[0])
    n.plug(n.n['Principled BSDF'].outputs[0],k.inputs[1]);n.plug(emit,k.inputs[2])
    out=n.n['Material Output'];out.location=(660,-445);n.plug(k.outputs[0],out.inputs[0])
def finish(m):
    m.cycles.emission_sampling='NONE';return m
def surf(name,c,mt=.2,rough=.52,sz=1.,grain=.045,dirty=.9,wet=False,sky=False,pat=None):
    m=mat(name,c,mt,rough);e=Nodes(m)
    bs=e.n['Principled BSDF'];bs.location=(20,147)
    v=e.node('NewGeometry').outputs['Position']
    norm=e.mapping(v,(1/sz,1/sz,.237/sz))
    coarse=e.noise(norm,2.2,7,.33)
    rain=e.noise(norm,18,5,.18)
    dots=e.noise(v,74/sz,4)
    pat=pat or (.128,.072,.035)
    stained=e.ramp(e.color(coarse,rain,.32),[(.221,tint(c,.128)),(.321,tint(c,.176)),(.39,pat),(.433,tint(c,.371)),(.56,tint(c,.923)),(.749,tint(c,1.36))])
    paint=e.color(c,stained,dirty)
    grit=e.ramp(dots,[(.294,.29),(.567,1.03),(.76,1.36)])
    albedo=e.color(paint,grit,.674,'MULTIPLY')
    e.plug(albedo,bs.inputs['Base Color'])
    rr0=e.ramp(rain,[(.197,.86),(.45,min(.88,rough+.18)),(.615,rough*.746),(.84,rough*.644)])
    if wet:
        wetmask=e.ramp(e.noise(v,.71,7,.29),[(.362,0),(.498,0),(.524,.996),(.61,1.)])
        e.plug(e.color(rr0,(.072,.072,.072),wetmask),bs.inputs['Roughness'])
        e.plug(wetmask,bs.inputs['Coat Weight']);bs.inputs['Coat Roughness'].default_value=.056
        e.plug(e.color(albedo,(.21,.296,.391),wetmask,'MULTIPLY'),bs.inputs['Base Color'])
        e.plug(e.calc('ADD',.23,e.calc('MULTIPLY',wetmask,.48)),bs.inputs['Metallic'])
        bumpweight=e.color((.44,.44,.44),(.027,.027,.027),wetmask)
    else:
        e.plug(rr0,bs.inputs['Roughness']);bumpweight=.297
    if grain:
        b=e.node('Bump');e.plug(bumpweight,b.inputs['Strength']);b.inputs['Distance'].default_value=grain
        e.plug(e.color(dots,coarse,.33),b.inputs['Height']);e.plug(b.outputs[0],bs.inputs['Normal'])
    if sky:depth_shader(m)
    return finish(m)
def far(name,c,mt=.29,rough=.48,light=0):
    m=mat(name,c,mt,rough,light);depth_shader(m);return finish(m)
# Surfaces outside the observation platform
ivory=surf('Limestone | mineral streaks',(.708,.631,.49),.16,.518,12,.184,1,sky=True)
bone=surf('Precast | lichen',(.397,.405,.365),.19,.54,6,.095,.888,sky=True,pat=(.072,.079,.043))
shell=surf('Satin magnesium | runoff',(.236,.276,.282),.7,.368,4,.064,.86,sky=True)
concrete=surf('Sunless concrete',(.163,.193,.194),.15,.67,6,.179,1,sky=True)
steel=far('Oxidised girder',(.093,.122,.138),.68,.527)
coal=far('Darkened hull',(.043,.061,.076),.61,.558)
black=far('Recesses',(.008,.014,.018),.21,.673)
glass=far('Smoked curtain',(.028,.066,.074),.71,.182)
grey=far('Edge trim',(.36,.368,.326),.35,.447)
trim=far('Titanium fascia',(.219,.204,.158),.631,.39)
lichen=far('Green roof',(.081,.092,.033),.06,.84)
brass=far('Faded amber',(.578,.188,.047),.28,.485)
dim=far('Last circuit',(1,.471,.13),.04,.19,3.1)
forest=far('Juniper',(.031,.071,.049),.025,.948)
# Hand-contact and floor materials
chalk=surf('Ivory enamel | distressed',(.541,.492,.357),.35,.456,.78,.012,1)
umber=surf('Rust bloom',(.174,.139,.091),.54,.549,.57,.019,1,pat=(.29,.103,.041))
metal=surf('Duralumin | brushed',(.166,.182,.178),.78,.312,.71,.008,.78)
lacquer=surf('Seats | flaked paint',(.212,.286,.265),.631,.344,.42,.007,1,pat=(.274,.091,.038))
dark=surf('Ferrochrome',(.047,.054,.062),.69,.413,.61,.012,.89)
rubber=mat('Rubber',(.016,.018,.022),.08,.771)
cork=mat('Dirt',(.041,.03,.016),.02,.899)
water=surf('Standing water | patches',(.124,.146,.16),.45,.44,.84,.012,.84,True)
ochre=surf('Safety paint',(.68,.363,.051),.32,.51,.38,.012,.68)
linen=surf('Ochre knit | faded edges',(.354,.085,.023),.0,.865,.484,.0076,.73,pat=(.217,.044,.013))
linen.node_tree.nodes['Principled BSDF'].inputs['Sheen Weight'].default_value=.34
fiber=mat('Wool threads',(.312,.059,.009),.0,.787)
old=surf('Discoloured paper',(.443,.401,.296),.072,.837,.22,.002,.718)
def extrude(b,points,offset,m):
    n=len(points)
    b.add(points+[p+offset for p in points],[tuple(reversed(range(n))),tuple(range(n,2*n))]+[(j,(j+1)%n,(j+1)%n+n,j+n) for j in range(n)],m)
def loft(b,sections,m,cap=True,wrap=True):
    """Loft through successive cross sections."""
    n=len(sections[0]);nn=len(sections);vs=[p for row in sections for p in row]
    faces=[]
    for i in range(nn-1):
        u=i*n;v=u+n
        faces.extend((u+j,u+(j+1)%n,v+(j+1)%n,v+j) for j in range(n if wrap else n-1))
    if cap:faces.extend([tuple(reversed(range(n))),tuple(range((nn-1)*n,nn*n))])
    b.add(vs,faces,m)
def curve(group,name,streams,size,m,detail=1):
    cr=bpy.data.curves.new(name,'CURVE');cr.dimensions='3D';cr.bevel_depth=size;cr.bevel_resolution=detail
    cr.use_fill_caps=True;cr.materials.append(m)
    for vs in streams:
        if len(vs)<2:continue
        k=cr.splines.new('POLY');k.points.add(len(vs)-1)
        k.points.foreach_set('co',[f for v in vs for f in (*v,1.)])
    obj=bpy.data.objects.new(name,cr);collection(group).objects.link(obj);return obj
def roundpoly(n,x=1,y=1,angle=0,ex=1):
    def smooth(c):return math.copysign(abs(c)**ex,c)
    return [(smooth(cos(tau*i/n+angle))*x,smooth(sin(tau*i/n+angle))*y) for i in range(n)]
def rectpath(b,sections,m):
    loft(b,[[p-d*w*.5-h*f*.5,p+d*w*.5-h*f*.5,p+d*w*.5+h*f*.5,p-d*w*.5+h*f*.5] for p,d,h,w,f in sections],m)
def tracks(b,points,w,h,m):
    cuts=[]
    for j,p in enumerate(points):
        f=points[min(len(points)-1,j+1)]-points[max(0,j-1)]
        lateral=Z.cross(f).normalized()
        up=f.cross(lateral).normalized()
        cuts.append((p,lateral,up,w,h))
    rectpath(b,cuts,m)
def soften(o):
    if o:
        o.data.polygons.foreach_set('use_smooth',[True]*len(o.data.polygons))
        o.data.set_sharp_from_angle(angle=radians(39))
def cubic(p,q,t,r,u):
    return p*(1-u)**3+3*q*(1-u)**2*u+3*t*(1-u)*u**2+r*u**3
