"""Pose the existing linked G1 in the two ASTERIA Blender sets directly from XML FK."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector,Quaternion
root=Path(__file__).resolve().parents[1]
class Rig:
    def __init__(self):
        source=root/'shot/independent.npz'
        if not source.is_file():source=root/'source/takes.npz'
        with np.load(source) as z:self.body=z['body'];links=json.loads(str(z['links']))
        col=next(c for c in bpy.data.collections if c.name.startswith('00 '))
        self.objects=[col.objects[x[1]] for x in links]
        assert len(self.objects)==len(col.objects)==35
        for ob in self.objects:
            ob.rotation_mode='QUATERNION'
            assert ob.parent==None and min(ob.scale)>.9999
        col.name='00 / Unitree G1 / P1.13 capture'
    def set(self,f,origin,yaw):
        q=Quaternion((0,0,1),yaw)
        for ob,t in zip(self.objects,self.body[f]):
            ob.location=Vector(origin)+q@Vector(t[:3])
            ob.rotation_quaternion=q@Quaternion(t[3:])
def build():return Rig()
