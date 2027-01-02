"""Use the existing station set. All transforms are from the new take, including the door."""
from pathlib import Path
from mathutils import Vector as V,Quaternion as Q
import numpy as np,sys,bpy,bmesh,json,os,math
F=Path(__file__).resolve().parent
base=F.parents[1]/'films/AfterTwelveYears_II'
plan=json.loads((base/'plan.json').read_text())
z=dict(np.load(F/'poses.npz'))
test='test' in sys.argv
bpy.ops.wm.open_mainfile(filepath=str(base/'AfterTwelveYears.blend'),load_ui=False)
s=bpy.context.scene;cam=s.camera;s.name="ASTERIA / P214"
prefs=bpy.context.preferences.addons['cycles'].preferences
try:
    prefs.compute_device_type='OPTIX';prefs.get_devices()
    for d in prefs.devices:d.use=d.type=='OPTIX'
    assert any(d.use for d in prefs.devices)
    s.cycles.device='GPU'
except Exception:
    s.cycles.device='CPU';s.cycles.denoiser='OPENIMAGEDENOISE'
s.render.resolution_percentage=100
s.render.resolution_x,s.render.resolution_y=(960,402) if test else (1536,644)
s.cycles.samples=3 if test else 5
s.render.use_motion_blur=False
cam.animation_data_clear();cam.data.animation_data_clear();cam.data.dof.use_dof=False
col=bpy.data.collections.new('P214 | five digits');s.collection.children.link(col)
mats={}
for name,kind,size,rgba in json.loads(str(z['meta'])):
    mesh=bpy.data.meshes.new(name);bm=bmesh.new()
    r,h,_=size
    if kind==6:
        bmesh.ops.create_cube(bm,size=2)
        for v in bm.verts:v.co=V([a*b for a,b in zip(size,v.co)])
    elif kind==5:
        bmesh.ops.create_cone(bm,cap_ends=True,segments=48,radius1=r,radius2=r,depth=2*h)
    else:
        assert kind in (2,3)
        bmesh.ops.create_uvsphere(bm,u_segments=40,v_segments=25,radius=r)
        if kind==3:
            for v in bm.verts:v.co.z+=h if v.co.z>0 else -h
    for face in bm.faces:face.smooth=kind in (2,3) or (kind==5 and len(face.verts)==4)
    bm.to_mesh(mesh);bm.free()
    ob=bpy.data.objects.new(name,mesh);col.objects.link(ob)
    if kind in (5,6):
        mod=ob.modifiers.new('Milled bevel','BEVEL');mod.width=min(.0028,.33*min(x for x in size if x));mod.segments=4;mod.harden_normals=True
        ob.modifiers.new('Face normals','WEIGHTED_NORMAL')
    key=str(rgba)
    if key not in mats:
        mat=bpy.data.materials.new('Anodized / '+name);mat.use_nodes=True
        bs=mat.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value=[max(.009,c**1.8) for c in rgba[:3]]+[1.]
        bs.inputs['Metallic'].default_value=.23 if rgba[0]<.18 else .64
        bs.inputs['Roughness'].default_value=.36 if rgba[0]<.18 else (.53 if name=='panel' else .29)
        mats[key]=mat
    ob.data.materials.append(mats[key])
old=bpy.data.objects['right_rubber_hand'];old.hide_render=True;old.hide_viewport=True
objects=[bpy.data.objects[str(n)] for n in z['names']]
for ob in objects:ob.animation_data_clear();ob.rotation_mode='QUATERNION'
org=V(z['origin']);offset=plan['power_frame']-int(z['power'])+1
s.frame_start=380+offset;s.frame_end=640+offset
out=F/('look' if test else 'plates');out.mkdir(exist_ok=True)
def frame(i):
    n=i+offset;s.frame_set(n)
    for ob,row in zip(objects,z['poses'][i-380]):
        ob.location=org+V(row[:3]);ob.rotation_quaternion=Q(row[3:])
    eye,look,lens=map(plan['frames'][i-47].get,('eye','look','lens'))
    if 380<=i<424:
        look=(look[0],look[1],look[2]+.068)
    elif 478<=i<567:
        u=(i-478)/89
        eye=(-.30+.116*u,-.53+.024*u,1.014-.073*u);look=(.038+.039*u,-.024,.976-.030*u);lens=44+5*u
    elif 567<=i<600:
        u=(i-567)/33
        eye=(-.80-.22*u,-.86-.17*u,1.24);look=(-.086,0,1.156);lens=39-4*u
    elif i>=600:
        u=(i-600)/40
        eye=(-1.38,-2.23-u*1.8,1.05);look=(-.11,.10,.88);lens=36-6*u
    cam.location=org+V(eye);cam.rotation_quaternion=(V(look)-V(eye)).to_track_quat('-Z','Y');cam.data.lens=lens
    bpy.context.view_layer.update()
if 'bake' in sys.argv:
    bpy.context.preferences.filepaths.save_version=0
    for i in range(380,641):
        frame(i)
        for ob in objects+[cam]:
            ob.keyframe_insert('location',frame=i+offset)
            ob.keyframe_insert('rotation_quaternion',frame=i+offset)
        cam.data.keyframe_insert('lens',frame=i+offset)
    s.render.filepath='//render/Dex_'
    s.frame_set(530+offset)
    path=F/'Switch_Dex.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True)
    names=list(z['names'])
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
    scene=bpy.context.scene
    assert bpy.data.objects['right_rubber_hand'].hide_render
    maxerr=0.
    for i in range(380,641):
        scene.frame_set(i+offset)
        for n,v in zip(names,z['poses'][i-380]):
            o=bpy.data.objects[str(n)]
            maxerr=max(maxerr,(o.matrix_world.translation-org-V(v[:3])).length,1.-abs(o.matrix_world.to_quaternion().dot(Q(v[3:]))))
    print('REOPEN',maxerr)
    assert maxerr<.00002
    (F/'bake.json').write_text(json.dumps(dict(frames=261,start=380+offset,end=640+offset,scene_offset=offset,max_mixed_error=maxerr,links=len(names),power_frame=563+offset)))
    sys.exit(0)
for i in ([405,452,492,529,547,566,582,623] if test else range(380,641)):
    path=out/f'{i:04d}.png'
    if path.is_file() and not test:continue
    frame(i)
    t=path.with_suffix('.part.png');s.render.filepath=str(t)
    bpy.ops.render.render(write_still=True);os.replace(t,path)
