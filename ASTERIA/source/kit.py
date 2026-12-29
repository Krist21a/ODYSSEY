"""Small CAD primitives for native Cycles renders. Model units are metres."""
from pathlib import Path
import bpy, math, os, sys, random, time, json
from math import pi,tau,sin,cos,radians
from mathutils import Vector,Quaternion,Matrix
from bpy_extras.object_utils import world_to_camera_view
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
draft='draft' in args
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.unit_settings.system='METRIC';s.render.engine='CYCLES'
s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast'
s.cycles.max_bounces=4;s.cycles.glossy_bounces=2;s.cycles.diffuse_bounces=2
s.cycles.use_denoising=True
s.cycles.sample_clamp_indirect=4
s.render.use_persistent_data=True
bpy.context.preferences.filepaths.save_version=0
s.world=bpy.data.worlds.new('Star field');s.world.use_nodes=True
def world(color,w):
    k=s.world.node_tree.nodes['Background']
    k.inputs[0].default_value=(*color,1);k.inputs[1].default_value=w
world((.07,.10,.18),.18)
s.cycles.device='CPU'
try:
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type='OPTIX';prefs.refresh_devices()
    for d in prefs.devices:d.use=d.type=='OPTIX'
    if any(d.use for d in prefs.devices):s.cycles.device='GPU'
except Exception as ex:print(ex)
s.cycles.denoiser='OPTIX' if s.cycles.device=='GPU' else 'OPENIMAGEDENOISE'
print(bpy.app.version_string,s.cycles.device,flush=True)
s.use_nodes=True
nt=s.node_tree;nt.nodes.clear()
src=nt.nodes.new('CompositorNodeRLayers');glow=nt.nodes.new('CompositorNodeGlare')
glow.glare_type='FOG_GLOW';glow.quality='HIGH'
glow.inputs['Threshold'].default_value=2.3;glow.inputs['Strength'].default_value=.42;glow.inputs['Size'].default_value=.36
end=nt.nodes.new('CompositorNodeComposite')
nt.links.new(src.outputs[0],glow.inputs[0]);nt.links.new(glow.outputs[0],end.inputs[0])
V=Vector
X,Y,Z=V((1,0,0)),V((0,1,0)),V((0,0,1))
I=(X,Y,Z)
def collection(name):
    col=bpy.data.collections.get(name)
    if col is None:
        col=bpy.data.collections.new(name);s.collection.children.link(col)
    return col
def mat(name,col,metal=.0,rough=.4,em=0):
    m=bpy.data.materials.new(name);m.diffuse_color=(*col,1);m.use_nodes=True
    b=m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value=(*col,1);b.inputs['Metallic'].default_value=metal;b.inputs['Roughness'].default_value=rough
    if em:
        b.inputs['Emission Color'].default_value=(*col,1);b.inputs['Emission Strength'].default_value=em
        m.cycles.emission_sampling='NONE'
    return m
def raw(name,v,f,materials,indices=None,group='Structure',bevel=0):
    me=bpy.data.meshes.new(name)
    me.from_pydata(v,[],f);me.update()
    for m in materials: me.materials.append(m)
    if indices is not None:me.polygons.foreach_set('material_index',indices)
    ob=bpy.data.objects.new(name,me);collection(group).objects.link(ob)
    if bevel:
        mod=ob.modifiers.new('Edge radii','BEVEL');mod.width=bevel;mod.segments=2;mod.harden_normals=True
        mod=ob.modifiers.new('Face normals','WEIGHTED_NORMAL');mod.keep_sharp=True
    return ob
class Batch:
    def __init__(self,group,name='Structure',bevel=0):
        self.group=group;self.name=name;self.v=[];self.f=[];self.mi=[];self.mats={};self.bevel=bevel
    def add(self,v,f,m):
        n=len(self.v)
        self.v.extend(v);self.f.extend(tuple(n+j for j in face) for face in f)
        self.mi.extend([self.mats.setdefault(m,len(self.mats))]*len(f))
    def box(self,c,size,m,basis=I):
        x,y,z=[d*.5*v for d,v in zip(size,basis)]
        c=V(c);a=c-x-y;b=c+x-y;d=c-x+y;e=c+x+y
        self.add([a-z,b-z,e-z,d-z,a+z,b+z,e+z,d+z],[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
    def beam(self,a,b,w,h,m):
        a=V(a);b=V(b);d=b-a
        if d.length<1e-6:return
        r=d.to_track_quat('Z','Y')
        self.box((a+b)*.5,(w,h,d.length),m,(r@X,r@Y,r@Z))
    def tube(self,a,b,r,m,count=10):
        a=V(a);b=V(b);q=(b-a).to_track_quat('Z','Y')
        x=q@X*r;y=q@Y*r
        off=[x*cos(i*tau/count)+y*sin(i*tau/count) for i in range(count)]
        self.add([p+t for p in [a,b] for t in off],[tuple(reversed(range(count))),tuple(range(count,count*2))]+[(i,(i+1)%count,(i+1)%count+count,i+count) for i in range(count)],m)
    def slab(self,xy,top,thickness,m):
        n=len(xy)
        self.add([(x,y,z) for z in (top-thickness,top) for x,y in xy],[tuple(reversed(range(n))),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],m)
    def flush(self):
        if not self.v:return
        ob=raw(self.name,self.v,self.f,self.mats,self.mi,self.group,self.bevel)
        self.v.clear();self.f.clear();self.mi.clear();return ob
def camera(n,p,t,lens=55,ortho=0,roll=0):
    m=bpy.data.cameras.new(n);o=bpy.data.objects.new(n,m)
    collection('90    /   Photography').objects.link(o)
    o.location=V(p);o.rotation_euler=((V(t)-V(p)).to_track_quat('-Z','Y')@Quaternion(Z,radians(roll))).to_euler()
    m.lens=lens;m.clip_start=.05;m.clip_end=500000;m.passepartout_alpha=1.
    if ortho:m.type='ORTHO';m.ortho_scale=ortho
    return o
def light(n,p,t,power,col,size=None):
    m=bpy.data.lights.new(n,'AREA' if size else 'SUN')
    o=bpy.data.objects.new(n,m);collection('91    /   Lighting').objects.link(o)
    o.location=V(p);o.rotation_euler=(V(t)-V(p)).to_track_quat('-Z','Y').to_euler()
    m.energy=power;m.color=col
    if size:m.shape='RECTANGLE';m.size,m.size_y=size
    else:m.angle=radians(.7)
    return o
def view(c,w,h):
    s.camera=c;s.render.resolution_x=w;s.render.resolution_y=h
    bpy.context.view_layer.update()
def project(c,loc):
    pt=world_to_camera_view(s,c,V(loc));return [round(pt.x,6),round(1-pt.y,6)]
def shoot(c,n,w,h,samples=22):
    if draft:
        w,h=map(int,[w*.45,h*.45]);samples=6
    view(c,w,h);s.cycles.samples=samples
    s.render.filepath=str(ROOT/('work' if draft else 'media')/(n+'.png'))
    print('Shooting',n,len(bpy.data.objects),sum(len(o.polygons) for o in bpy.data.meshes),flush=True)
    bpy.ops.render.render(write_still=True)
def save(n,c,w,h):
    if draft:return
    view(c,w,h)
    s.render.filepath='//../work/'+n;s.cycles.samples=32;s.render.use_persistent_data=False
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            sp=area.spaces.active;sp.region_3d.view_perspective='CAMERA';sp.region_3d.view_camera_zoom=7
            sp.shading.color_type='MATERIAL';sp.shading.show_cavity=True;sp.shading.cavity_type='WORLD'
            sp.overlay.show_overlays=False;sp.clip_start=.02 if n!='Station' else 1;sp.clip_end=500000
    for fn,label in [('assets/unitree_g1/LICENSE','Unitree / BSD license'),('assets/earth_source.txt','NASA / Blue Marble')]:
        bpy.data.texts.new(label).write((ROOT/fn).read_text(encoding='utf-8-sig'))
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'blender'/(n+'.blend')),compress=True)
