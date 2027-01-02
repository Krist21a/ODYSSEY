"""Single G1 for P1.14. The mesh and rotation pivot exactly match the XML visual geometry."""
from pathlib import Path
from mathutils import Vector, Quaternion
import bpy
import numpy as np
import json,math

BASE=Path(__file__).resolve().parent.parent
ASSETS=BASE.parents[1]/'ASTERIA'/'assets'/'unitree_g1'/'assets'

def _paint(name,color,metal,rough,coat):
    m=bpy.data.materials.new('G1 114 / '+name)
    m.diffuse_color=(*color,1.)
    m.use_nodes=True
    p=m.node_tree.nodes.get('Principled BSDF')
    for k,v in (('Base Color',m.diffuse_color),('Metallic',metal),('Roughness',rough),('Coat Weight',coat),('Coat Roughness',.17)):
        p.inputs[k].default_value=v
    return m

def hide_stand():
    for c in bpy.data.collections:
        if 'Unitree G1' in c.name and 'stand' in c.name:
            objs=tuple(c.objects)
            c.hide_render=True
            c.hide_viewport=True
            for o in objs:o.hide_render=True;o.hide_viewport=True

class Rig:
    def __init__(self):
        hide_stand()
        col=bpy.data.collections.new('P1.14 / Unitree G1 / live trajectory')
        bpy.context.scene.collection.children.link(col)
        self.collection=col
        self.objects=[]
        with np.load(BASE/'source'/'takes.npz',allow_pickle=False) as z:
            self.body=z['body']
            self.links=json.loads(str(z['links']))
        assert self.body.shape==(700,35,7) and len(self.links)==35
        paints={'metal':_paint('Pearl titanium',(.588,.624,.662),.46,.295,.22),
                'black':_paint('Graphite',(.025,.031,.041),.33,.29,.20),
                'head':_paint('Smoked visor',(.014,.023,.036),.27,.202,.49)}
        for b,t,file,paint,off in self.links:
            fv=np.fromfile(str(ASSETS/file),offset=84,dtype=[('n','3f'),('v','(3,3)f'),('attr','u2')])['v'].reshape(-1,3)
            verts,faces=np.unique(fv,axis=0,return_inverse=True)
            me=bpy.data.meshes.new('114 / '+t)
            me.from_pydata(verts.tolist(),[],faces.reshape(-1,3).tolist())
            me.update()
            me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),dtype=bool))
            me.set_sharp_from_angle(angle=math.radians(38.))
            me.materials.append(paints['head' if t=='head_link' else paint])
            o=bpy.data.objects.new('G1 / '+t,me)
            o.rotation_mode='QUATERNION'
            col.objects.link(o)
            self.objects.append(o)
        self.set(75,(0,0,0),0)
    def set(self,f,origin,yaw):
        if not 75<=f<650:raise ValueError('Expected a controller frame in 75..649')
        q=Quaternion((0.,0.,1.),float(yaw))
        v=Vector(origin)
        for o,next_pose in zip(self.objects,self.body[f]):
            o.location=v+q@Vector(next_pose[:3])
            o.rotation_quaternion=q@Quaternion(next_pose[3:])
        return self

def build():
    return Rig()
