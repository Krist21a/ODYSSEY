"""Chapter 01. Re-light and distress the original hall from the plan."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'source'))
from patina import *
s.name='ASTERIA   /   A single receiver'
s.view_settings.exposure=-.65
world((.043,.071,.138),.17)
with bpy.data.libraries.load(str(ROOT/'blender/Sector.blend'),link=False) as (ids,out):
    out.collections=[n for n in ids.collections if n.startswith(('00    /','01    /','11    /'))]
for g in out.collections:
    s.collection.children.link(g)
    g.hide_render=False;g.hide_viewport=False
    print(g.name,len(g.objects),flush=True)
# The robot has not moved. Keep the original materials on the factory model.
wall=surf('Lacquer losing adhesion',(.46,.51,.52),.33,.476,1.7,.011,.897)
tile=surf('Damp floor',(.145,.176,.18),.41,.44,1.624,.017,.872,True)
joint=surf('Titanium in damp air',(.177,.218,.247),.64,.359,.84,.011,.894)
icebox=surf('Privacy glass | mineral deposits',(.014,.043,.05),.53,.204,1.68,.004,.63,pat=(.081,.053,.026))
signal=mat('Weak standby',(.246,.578,.731),.21,.429,2.75)
strip=mat('Last of the light',(.51,.746,.96),.179,.34,4.1)
lamp=mat('Emergency',(1,.271,.037),.084,.34,6.2)
palette={'Alumina':wall,'Wall cladding':wall,'Pale armour':tile,'Glass':icebox,'Titanium':joint,'Basalt':dark,'Steel':dark,'White light':strip,'Horizon':signal,'Deck / ice':metal,'Deck / metal':joint,'Standby':lamp}
for g in out.collections:
    if g.name.startswith('00'):continue
    for obj in g.objects:
        if obj.type=='LIGHT':
            if obj.name.startswith('Rim'):obj.data.energy*=1.16
            elif obj.name.startswith('Berths'):obj.data.energy*=1.65
            elif obj.name.startswith('Light stripe'):obj.data.energy*=1.1
            elif obj.name.startswith('Softbox'):obj.data.energy*=.42
            elif obj.name.startswith('Key'):obj.data.energy*=.879
            continue
        for slot in obj.material_slots:
            if slot.material:
                nm=slot.material.name.split('.')[0]
                if nm in palette:slot.material=palette[nm]
        # One failed bank, one remaining illuminated module.
        if obj.name.startswith('Equipment'):
            mats=obj.data.materials
            mats.append(dark);mats.append(lamp)
            for p in obj.data.polygons:
                if mats[p.material_index] in [strip,signal] and p.center.y>0:
                    p.material_index=len(mats)-2 if abs(p.center.x+67.8)>1.7 else len(mats)-1
R.seed(2075)
b=Batch('15    /   Aftermath','Detached panels',.005)
for j in range(13):
    x=rand(-69,-60.42);y=rand(2.18,6.44)
    a=rand(0,tau);f=V((cos(a),sin(a),0));t=Z.cross(f)
    b.box((x,y,.051),(rand(.21,1.64),rand(.09,.284),.035),pick([metal,wall,dark,joint]),(f,t,Z))
for j in range(34):
    x=rand(-73,-58);y=rand(-2.6,6.32)
    if (x+60)**2+y*y<3.84:continue
    a=rand(0,tau);f=V((cos(a),sin(a),0));t=Z.cross(f)
    b.box((x,y,.022),(.224,.286,.0025),old,(f,t,Z))
for q in [-1,1]:
    for i in range(49):
        x=-75+i*.62
        if abs(x+60)<2.9:continue
        if i%23>15 and q>0:
            b.box((x,3.15*q,.035),(.618,.155,.017),dark)
    for i in range(3):
        p=V((-68+i*4.11,6.84*q,3.522))
        b.box(p,(3.14,.37,.178),dark)
        if i!=1:b.box(p-Z*.107,(2.869,.176,.045),lamp if i==0 else strip)
b.flush()
b=Batch('15    /   Aftermath','Fragments and airborne dust')
fleck=mat('Suspended dust',(.536,.539,.451),.03,.696,.71)
for j in range(1661):
    p=V((rand(-75,-54),rand(-4,6.4),.033))
    if p.y<1.79 and p.x>-63 and rr()>.23:continue
    r=rand(.004,.043) if p.y>1 else rand(.003,.014)
    if (p.x+60)**2+p.y**2<3.511:r*=.56;p.z=.043
    a=rand(0,tau);f=V((cos(a),sin(a),0));t=Z.cross(f)
    b.box(p,(r*1.792,r*.748,r),pick([umber,joint,cork,metal]),(f,t,Z))
for j in range(1547):
    p=V((rand(-71,-56),rand(-1,7),rand(0,4.48)))
    r=rand(.001,.009);b.add([p-Y*r,p+Y*r,p+Z*r],[(0,1,2)],fleck)
b.flush()
def catenary(a,c,h,q):return [mix(V(a),V(c),j/32)-Z*h*4*(1-j/32)*j/32+Y*q*sin(j*pi/32) for j in range(33)]
cables=[]
for j in range(9):
    cables.append(catenary((-73.64,6.5,5.7),(-65.44,6.4,4.37),rand(1.69,3.1),rand(-.83,.272)))
for j in range(10):
    cables.append(catenary((-66.04,6.48,4.39),(-59.46,6.473,3.78),rand(.36,2.69),rand(-.96,.099)))
for j in range(4):
    p=(-65+rand(-.16,.23),5.45,4.21)
    cables.append([V(p)+V((.606*cos(j),.13*sin(k*.4+j),-k*.241)) for k in range(R.randint(13,17))])
    cables.append(catenary((-73,4.19,7.618),(-65,1.741,7.511),rand(2,5.22),rand(-.61,.153)))
for j in range(6):
    cables.append([V((-61.84+q/10+.266*cos(q*.224),2.13+q*.061+.83*sin(j*.47+q*.148),.043)) for q in range(63)])
curve('15    /   Aftermath','Loose cabling',cables,.022,dark,2)
light('Edge of sole active port',(-60.79,-2.413,2.198),(-60,0,.9),68,(.454,.77,1),(.63,1.97))
c=light('Dormant bay',(-67.88,6.026,3.24),(-67.88,4.24,.44),172,(1,.286,.085),(2.34,.181))
light('Pool of daylight',(-65.75,-.62,7.26),(-63,3,0),1130,(.61,.81,1),(1.91,2.35))
light('Power bleed',(-72,-1.4,4.87),(-73,4,.28),288,(.29,.554,1),(2.6,1.1))
light('Door bounce',(-75.2,2.61,3.42),(-72,0,1.2),142,(1,.436,.152),(2.1,2.3))
m=bpy.data.materials.new('Suspended condensation');e=Nodes(m,True)
scatter=e.node('VolumeScatter');scatter.inputs['Density'].default_value=.0097;scatter.inputs['Anisotropy'].default_value=.415
scatter.inputs['Color'].default_value=(.576,.77,.85,1)
e.plug(scatter.outputs[0],e.node('OutputMaterial').inputs['Volume'])
b=Batch('15    /   Aftermath','Haze');b.box((-64,0,4),(29,19,8),m)
haze=b.flush();haze.display_type='WIRE'
s.cycles.volume_bounces=0
camera1=camera('01   /   A signal',(-54.24,-3.298,.734),(-60,.66,1.143),39)
camera1.data.dof.use_dof=True;camera1.data.dof.focus_distance=6.63;camera1.data.dof.aperture_fstop=5.2
s.cycles.adaptive_threshold=.022
save('Receiver',camera1,2880,1440)
shoot(camera1,'Receiver',2880,1440,56)
