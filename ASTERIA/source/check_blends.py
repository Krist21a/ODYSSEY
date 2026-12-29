"""Headless validation of saved, standalone scene files."""
import bpy,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
for name in ('Station','Sector','Overlook','Solitude','Receiver'):
    file=root/'blender'/(name+'.blend')
    bpy.ops.wm.open_mainfile(filepath=str(file),load_ui=False)
    g=bpy.context.scene
    pictures=[i for i in bpy.data.images if i.source=='FILE' and i.filepath]
    assert not [i.name for i in pictures if not i.packed_file]
    assert g.camera is not None and g.render.engine=='CYCLES'
    if name!='Station':
        assert len(next(c for c in bpy.data.collections if c.name.startswith('00    /')).objects)==35
    if name=='Sector':
        assert next(c for c in bpy.data.collections if c.name.startswith('11    /')).hide_render
    if name=='Solitude':
        assert len([c for c in g.objects if c.type=='CAMERA'])==3
        assert not bpy.data.libraries
        assert not any('Study' in i.filepath for i in pictures)
    points=sum(len(m.polygons) for m in bpy.data.meshes)
    print(name,points,'faces,',len(pictures),'packed, camera',g.camera.name,flush=True)
