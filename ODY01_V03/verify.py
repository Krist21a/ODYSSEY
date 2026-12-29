"""Open the saved ASTERIA blend in Blender and run this script with -P."""
import json, math
import bpy
import numpy as np
from pathlib import Path

out=Path(__file__).resolve().parent
tr=np.load(out.parent/'p1/motion.npz',allow_pickle=False)
s=bpy.context.scene
folder=Path(bpy.data.filepath)
assert folder.parent==out and folder.stem.startswith('ODY01_')
assert s.frame_end==251 and s.render.fps==25
assert len([o for o in s.objects if o.type=='CAMERA'])==10
assert all(im.packed_file for im in bpy.data.images if im.source=='FILE')
assert 'UNITREE LICENSE' in bpy.data.texts
assert 'NASA Blue Marble / source' in bpy.data.texts
asset=next(collection for collection in s.collection.children if collection.name.startswith('VESPER'))
robot=list(asset.all_objects)
labels=[o.name for o in robot if o.type=='FONT']
images=[n.name for o in robot for m in o.material_slots if m.material and m.material.use_nodes for n in m.material.node_tree.nodes if n.type=='TEX_IMAGE']
assert not labels and not images, (labels,images)
assert not any('logo_link' in o.name or o.name.startswith('G1 / head_link') for o in robot)
helmet=bpy.data.objects['Ceramic / uninterrupted crown']
local=np.array([v.co[:] for v in helmet.data.vertices])*1000
cranium=(local.max(0)-local.min(0)).round(3)
# Spline interpolation between the nominal 82 mm half-width stations
# reaches 82.104 mm. Compare with the sampled surface used for export.
np.testing.assert_allclose(cranium,[197.665,164.207,214.],atol=.005,rtol=0)
max_p=max_q=0.
count=0
bones=[bpy.data.objects[str(n)] for n in tr['names'][1:]]
for frame,pose in enumerate(tr['body'],1):
    s.frame_set(frame)
    for obj,row in zip(bones,pose[1:]):
        p,q,scale=obj.matrix_world.decompose()
        p=np.array(p);q=np.array(q);r=row[3:]
        c=abs(q@r/(np.linalg.norm(q)*np.linalg.norm(r)))
        max_p=max(max_p,float(np.linalg.norm(p-row[:3])))
        max_q=max(max_q,2*math.acos(min(1.,c)))
        count+=1
assert max_p<1e-6 and max_q<2e-5 and count==7530
report=dict(scene=folder.name,blender=bpy.app.version_string,frames=251,objects=len(s.objects),
            packed=[im.name for im in bpy.data.images if im.packed_file],
            cameras=sorted(o.name for o in s.objects if o.type=='CAMERA'),
            transforms=count,max_position_delta_m=max_p,max_orientation_delta_rad=max_q,
            helmet_mm_xyz=cranium.tolist(),robot_objects=len(robot),body_text=len(labels),body_image_textures=len(images),
            visual_only=True,simulation='P1 / p1/motion.npz')
(out/(folder.stem+'_check.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
print('PASS',count,max_p,max_q)
