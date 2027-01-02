"""Clear two isolated gravel pieces in the Receiver set. Operates only in memory."""
import bpy
import bmesh
from mathutils import Vector

_PROP='Fragments and airborne dust'
# In original Receiver vertex order. World-space bounds protect against changed assets.
_TARGETS=(
    (6928,(-63.096859,1.085168,.014626),(-63.028065,1.147413,.051374)),
    (4720,(-68.260323,4.646227,.023571),(-68.223747,4.670998,.042429)),
)

def dress(name):
    if name!='Receiver':
        return 0
    ob=bpy.context.scene.objects[_PROP]
    if ob.get('p114_gravel_removed',False):
        return 0
    if len(ob.data.vertices)!=15409 or ob.modifiers or ob.data.users!=1:
        raise RuntimeError('Unexpected Receiver prop mesh. No changes applied.')
    bm=bmesh.new()
    try:
        bm.from_mesh(ob.data)
        bm.verts.ensure_lookup_table()
        remove=[]
        for index,low,high in _TARGETS:
            verts=[bm.verts[i] for i in range(index,index+8)]
            members=set(verts)
            faces={f for v in verts for f in v.link_faces}
            if len(faces)!=6 or any(e.other_vert(v) not in members for v in verts for e in v.link_edges):
                raise RuntimeError('Target is not a separate gravel mesh.')
            world=[ob.matrix_world@v.co for v in verts]
            for op,bound in ((min,low),(max,high)):
                measured=Vector(op(p[i] for p in world) for i in range(3))
                if (measured-Vector(bound)).length>1.e-5:
                    raise RuntimeError('Unexpected gravel location.')
            remove.extend(verts)
        bmesh.ops.delete(bm,geom=remove,context='VERTS')
        assert len(bm.verts)==15393 and len(bm.faces)==len(ob.data.polygons)-12
        bm.to_mesh(ob.data)
        ob.data.update()
        ob['p114_gravel_removed']=True
        return 2
    finally:
        bm.free()
