"""In-memory validation only. A fresh source file is loaded for each test."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from rig114 import BASE,ASSETS,bpy,np
from rig_dress import dress,_PROP
def raw(o):
    x=np.empty(len(o.data.vertices)*3,dtype=np.float32)
    o.data.vertices.foreach_get('co',x)
    return x.reshape(-1,3)
def faces(o):
    return [(p.material_index,tuple(p.vertices)) for p in o.data.polygons]
reference=None
for source in [ASSETS.parents[2]/'blender'/'Receiver.blend',BASE/'shot/LastShift_Receiver.blend']:
    bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False)
    s=bpy.context.scene
    data=s.objects[_PROP]
    orig=raw(data)
    print(source,len(data.data.vertices),len(data.data.polygons),data.data.users,flush=True)
    if data.get('p114_gravel_removed',False):
        assert dress('Receiver')==0 and np.array_equal(orig,reference) and faces(data)==expected_faces
        print('Previously dressed. Geometry matches the filtered original.',flush=True)
        continue
    removed=set(range(4720,4728))|set(range(6928,6936))
    remap={v:i for i,v in enumerate(x for x in range(len(orig)) if x not in removed)}
    expected_faces=[(m,tuple(remap[v] for v in f)) for m,f in faces(data) if not set(f)&removed]
    assert dress('Solitude')==0 and dress('Receiver')==2 and dress('Receiver')==0
    expect=np.delete(orig,np.r_[4720:4728,6928:6936],axis=0)
    assert np.array_equal(raw(data),expect) and faces(data)==expected_faces
    reference=expect
    print('Unremoved vertices identical',len(expect),flush=True)
