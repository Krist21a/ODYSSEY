import bpy
from pathlib import Path
from mathutils import Vector
F=Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(F.parents[1]/'ASTERIA/blender/Solitude.blend'),load_ui=False)
s=bpy.context.scene
print(s.camera.location[:],s.view_settings.view_transform,s.world.name)
for c in bpy.data.collections:
 print(c.name,len(c.objects))
 if c.name.startswith('00 '):continue
 for o in c.objects:
    if o.hide_render:continue
    p=[o.matrix_world@Vector(x) for x in o.bound_box]
    print(' ',o.name,[(round(min(t),2),round(max(t),2)) for t in zip(*p)],','.join(m.name for m in o.material_slots)[:60])
print('textures',[(im.name,im.packed_file is not None) for im in bpy.data.images])
