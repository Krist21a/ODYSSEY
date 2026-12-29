"""ASTERIA fabrication helpers. Geometry uses metres. Front is +X, up is +Z."""
import bpy, bmesh, math, os, sys, random, json
from math import pi, sin, cos, radians, sqrt
import numpy as np
from pathlib import Path
from mathutils import Vector, Euler, Matrix, Quaternion
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.engine='CYCLES'
bpy.context.preferences.filepaths.save_version=0
scene.unit_settings.system='METRIC'
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.render.resolution_percentage=100
scene.render.resolution_x=2560
scene.render.resolution_y=1440
scene.render.fps=25
scene.frame_start=1;scene.frame_end=251
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB'
scene.cycles.max_bounces=5
scene.cycles.diffuse_bounces=2
scene.cycles.glossy_bounces=3
scene.cycles.use_denoising=True
scene.cycles.samples=32
scene.cycles.sample_clamp_indirect=5
scene.world=bpy.data.worlds.new('Deep field')
scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.004,.009,.023,1)
scene.world.node_tree.nodes['Background'].inputs[1].default_value=.14
scene.render.film_transparent=False
random.seed(508)
def device():
    try:
        p=bpy.context.preferences.addons['cycles'].preferences
        for api in ['OPTIX','CUDA']:
            p.compute_device_type=api;p.refresh_devices()
            enabled=False
            for d in p.devices:
                d.use=(d.type==api)
                if d.use:enabled=True
            if enabled:
                scene.cycles.device='GPU'
                print('Rendering with',api,flush=True)
                return
    except Exception as e: print(e)
    scene.cycles.device='CPU'
def collection(name):
    global coll
    coll=bpy.data.collections.new(name)
    scene.collection.children.link(coll)
    return coll
def finish(o,loc=(0,0,0),rot=None,par=None):
    coll.objects.link(o)
    if par!=None:o.parent=par
    o.location=loc
    if rot!=None:
        if isinstance(rot,Quaternion):
            o.rotation_mode='QUATERNION';o.rotation_quaternion=rot
        else:o.rotation_euler=rot
    return o
def empty(name,loc=(0,0,0),rot=None,par=None):
    o=bpy.data.objects.new(name,None);o.empty_display_size=.028;o.empty_display_type='PLAIN_AXES'
    return finish(o,loc,rot,par)
def mat(name,rgb,metal=0.,rough=.35,grain=0,light=0,coat=0):
    m=bpy.data.materials.new(name)
    m.diffuse_color=(*rgb,1);m.use_nodes=True
    n=m.node_tree.nodes;l=m.node_tree.links
    b=n['Principled BSDF']
    for k,v in [('Base Color',(*rgb,1)),('Metallic',metal),('Roughness',rough),('Coat Weight',coat),('Coat Roughness',.12)]:
        b.inputs[k].default_value=v
    if light:
        b.inputs['Emission Color'].default_value=(*rgb,1)
        b.inputs['Emission Strength'].default_value=light
    if grain:
        coord=n.new('ShaderNodeTexCoord');coord.location=(-1100,0)
        tex=n.new('ShaderNodeTexNoise');tex.location=(-860,0)
        tex.inputs['Scale'].default_value=grain;tex.inputs['Detail'].default_value=4.5
        l.new(coord.outputs['Object'],tex.inputs['Vector'])
        rem=n.new('ShaderNodeMapRange');rem.location=(-460,0)
        for k,v in [('From Min',.20),('From Max',.8),('To Min',max(.04,rough-.068)),('To Max',rough+.083)]:
            rem.inputs[k].default_value=v
        l.new(tex.outputs['Fac'],rem.inputs['Value']);l.new(rem.outputs[0],b.inputs['Roughness'])
        bump=n.new('ShaderNodeBump');bump.location=(-470,-260)
        bump.inputs['Strength'].default_value=.088
        bump.inputs['Distance'].default_value=.00018 if grain>40 else .00052
        l.new(tex.outputs['Fac'],bump.inputs['Height'])
        if grain<100: l.new(bump.outputs[0],b.inputs['Normal'])
        if grain>=100:
            rem.inputs['To Min'].default_value=rough-.026
            rem.inputs['To Max'].default_value=rough+.033
    return m
white=mat('Porcelain | ceramic 01',(.75,.787,.788),.32,.265,145,coat=.24)
bone=mat('Lunar white | MLI',(.49,.54,.56),.46,.33,95)
titan=mat('Bead blasted Ti-6Al-4V',(.255,.294,.335),.85,.31,135)
alu=mat('Cut aluminium',(.64,.71,.76),.92,.23,240)
gun=mat('Anodized pewter',(.083,.108,.14),.82,.305,170)
dark=mat('Graphite C40',(.024,.038,.054),.62,.34,130)
rubber=mat('Elastomer',(.009,.014,.020),.08,.565,190)
void=mat('Recess',(.002,.004,.009),.24,.345)
visor=mat('Obsidian | multilayer visor',(.006,.018,.028),.67,.135,coat=.52)
lens=mat('Coated optical stack',(.005,.038,.076),.73,.102,coat=.8)
orange=mat('Signal vermilion',(.99,.139,.024),.31,.255,125,coat=.23)
gold=mat('Captive brass',(.9,.41,.095),.82,.28)
cyan=mat('Telemetry | ice',(.035,.78,1),.12,.15,light=5)
amber=mat('Telemetry | warm',(1,.18,.026),.15,.2,light=5)
lamp=mat('Work strip',(.79,.92,1),.1,.2,light=3.1)
me_cache={}
def newmesh(name,v,f,m,bevel=0,smooth=False):
    me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.update()
    if bevel:
        bm=bmesh.new();bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
        edges=[e for e in bm.edges if e.is_manifold and e.calc_face_angle(0)>.28]
        if edges:bmesh.ops.bevel(bm,geom=edges,offset=bevel,segments=3,affect='EDGES',clamp_overlap=True,profile=.5,harden_normals=True)
        for e in bm.edges:
            if e.is_manifold:e.smooth=e.calc_face_angle(0)<.94
        bm.to_mesh(me);bm.free()
    for p in me.polygons:p.use_smooth=bool(smooth or bevel)
    me.materials.append(m)
    return me
def instance(name,me,pos,rot,par,normals):
    o=bpy.data.objects.new(name,me)
    if normals:
        mod=o.modifiers.new('Machined highlights','WEIGHTED_NORMAL')
        mod.keep_sharp=True;mod.weight=40
    return finish(o,pos,rot,par)
def mesh(name,v,f,m,bevel=0,par=None,pos=(0,0,0),rot=None,smooth=False):
    return instance(name,newmesh(name,v,f,m,bevel,smooth),pos,rot,par,bevel)
def block(name,p,s,m,b=0,rot=None,par=None):
    k=('b',tuple(s),m.name,b)
    if k not in me_cache:
        x,y,z=[a*.5 for a in s]
        v=[(i*x,j*y,l*z) for i,j,l in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
        f=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
        me_cache[k]=newmesh(name,v,f,m,b)
    return instance(name,me_cache[k],p,rot,par,b)
def cyl(name,p,r,depth,m,axis='Z',b=0,par=None,n=36):
    k=('c',r,depth,m.name,b,n)
    if k not in me_cache:
        v=[(r*cos(2*pi*i/n),r*sin(2*pi*i/n),z) for z in [-.5*depth,.5*depth] for i in range(n)]
        f=[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]+[tuple(reversed(range(n))),tuple(range(n,n*2))]
        me_cache[k]=newmesh(name,v,f,m,b)
        if not b and n>10:
            for i in range(n):me_cache[k].polygons[i].use_smooth=True
    rot={'X':(0,pi/2,0),'Y':(pi/2,0,0),'Z':None}.get(axis) if isinstance(axis,str) else axis
    return instance(name,me_cache[k],p,rot,par,b)
def rail(name,a,b,r,m,par=None,n=16):
    a=Vector(a);b=Vector(b)
    return cyl(name,(a+b)*.5,r,(b-a).length,m,(b-a).to_track_quat('Z','Y'),par=par,n=n)
def beam(name,a,b,w,d,m,bevel=0,par=None):
    a=Vector(a);b=Vector(b)
    return block(name,(a+b)/2,(w,d,(b-a).length),m,bevel,(b-a).to_track_quat('Z','Y'),par)
def hose(name,points,r,m,par=None):
    c=bpy.data.curves.new(name,'CURVE');c.dimensions='3D';c.bevel_depth=r;c.bevel_resolution=3;c.resolution_u=6
    sp=c.splines.new('BEZIER');sp.bezier_points.add(len(points)-1)
    for b,p in zip(sp.bezier_points,points):
        b.co=p;b.handle_left_type=b.handle_right_type='AUTO'
    c.materials.append(m)
    return finish(bpy.data.objects.new(name,c),par=par)
def loft(name,rows,m,b=.002,par=None,p=(0,0,0),rot=None,exp=.55,n=24):
    # Centre x,y and half-widths rx,ry at each z. Superellipse sections.
    v=[];f=[]
    for z,x,y,rx,ry in rows:
        for i in range(n):
            a=2*pi*(i+.5)/n
            v.append((x+rx*math.copysign(abs(cos(a))**exp,cos(a)),y+ry*math.copysign(abs(sin(a))**exp,sin(a)),z))
    for j in range(len(rows)-1):
        for i in range(n):
            a=j*n+i;c=j*n+(i+1)%n;f.append((a,c,c+n,a+n))
    f.extend([tuple(reversed(range(n))),tuple(range(len(v)-n,len(v)))])
    return mesh(name,v,f,m,b,par,p,rot,True)
def face(name,coords,x,t,m,b,par=None):
    n=len(coords);v=[(xx,y,z) for xx in [x-t/2,x+t/2] for y,z in coords]
    f=[tuple(reversed(range(n))),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    return mesh(name,v,f,m,b,par)
def marking(s,p,size,m,par=None,orient='X',scale=1,depth=.00012,spacing=1):
    c=bpy.data.curves.new('Engraving','FONT');c.body=s;c.align_x='CENTER';c.align_y='CENTER';c.size=size;c.extrude=depth;c.resolution_u=5;c.space_character=spacing
    c.materials.append(m)
    rotation={'X':(pi/2,0,pi/2),'Y':(pi/2,0,pi),'-Y':(pi/2,0,0),'-X':(pi/2,0,-pi/2),'Z':(0,0,pi/2)}
    o=finish(bpy.data.objects.new(s,c),p,rotation[orient],par)
    o.scale.x=scale
    return o
def bolt(p,r,axis='X',par=None,metal=alu):
    cyl('Counterbore',p,r*1.24,r*.66,rubber,axis,.00012,par,24)
    cyl('Fastener',p,r,r*.81,metal,axis,.0001,par,16)
    cyl('Hex key',p,r*.52,r*.85,void,axis,0,par,6)
def camera(name,at,target,mm,aperture=0,roll=0):
    cd=bpy.data.cameras.new(name);cd.lens=mm;cd.clip_start=.02;cd.clip_end=500;cd.passepartout_alpha=1
    v=Vector(target)-Vector(at)
    o=finish(bpy.data.objects.new(name,cd),at,v.to_track_quat('-Z','Y')@Quaternion((0,0,1),radians(roll)))
    if aperture:
        cd.dof.use_dof=True;cd.dof.focus_distance=v.length;cd.dof.aperture_fstop=aperture;cd.dof.aperture_blades=7
    return o
def area(name,at,to,energy,sx,sy,color):
    l=bpy.data.lights.new(name,'AREA');l.energy=energy;l.shape='RECTANGLE';l.size=sx;l.size_y=sy;l.color=color
    return finish(bpy.data.objects.new(name,l),at,(Vector(to)-Vector(at)).to_track_quat('-Z','Y'))
