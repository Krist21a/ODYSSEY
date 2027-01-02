"""Check the already embedded Blender meshes against every visual triangle in the G1 XML."""
import sys,json,math,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from rig114 import *
from xml.etree import ElementTree
def order(v):
    return v[np.lexsort(v.T)]
def canonical(f):
    # Compare oriented triangles. First vertex choice is arbitrary, winding is not.
    a=f.reshape(-1,3)
    b=(np.argmin(a,axis=1)[:,None]+np.arange(3)[None,:])%3
    return order(np.take_along_axis(a,b,axis=1))
def compare(v,f,points):
    source,si=np.unique(points.reshape(-1,3),axis=0,return_inverse=True)
    actual,ai=np.unique(v,axis=0,return_inverse=True)
    if not np.array_equal(source,actual):
        return False,False,(len(source),len(actual))
    return True,np.array_equal(canonical(ai[f]),canonical(si)),(len(source),len(actual))
with np.load(BASE/'source/takes.npz') as z:links=json.loads(str(z['links']))
tree=ElementTree.parse(ASSETS.parent/'g1.xml')
files={v.get('name',Path(v.get('file')).stem):v.get('file') for v in tree.findall('asset/mesh')}
links2=[[b.get('name'),g.get('mesh'),files[g.get('mesh')],g.get('material','metal'),np.fromstring(g.get('pos','0 0 0'),sep=' ').tolist()] for b in tree.findall('.//worldbody//body') for g in b.findall("geom[@class='visual']")]
assert links==links2
summary={}
for name in ('Receiver','Solitude'):
    bpy.ops.wm.open_mainfile(filepath=str(ASSETS.parents[2]/'blender'/(name+'.blend')),load_ui=False)
    col=next(c for c in bpy.data.collections if c.name.startswith('00 '))
    assert len(col.objects)==len(links)==35
    summary[name]=[]
    for bone,mesh,file,paint,offset in links:
        o=col.objects[mesh];data=o.data
        assert o.parent==None and np.allclose(o.scale[:],[1.,1.,1.]) and not o.modifiers and not o.constraints
        v=np.empty(len(data.vertices)*3,dtype=np.float32)
        data.vertices.foreach_get('co',v)
        data.calc_loop_triangles()
        f=np.empty(len(data.loop_triangles)*3,dtype=np.int32)
        data.loop_triangles.foreach_get('vertices',f)
        raw=np.fromfile(str(ASSETS/file),offset=84,dtype=[('n','3f'),('v','(3,3)f'),('attr','u2')])['v']
        a,b,t=compare(v.reshape(-1,3),f,raw)
        if not (a and b):print('mismatch',name,mesh,t,a,b,len(raw),len(f)//3,flush=True)
        summary[name].append(dict(mesh=mesh,source=file,sha256=hashlib.sha256((ASSETS/file).read_bytes()).hexdigest(),vertices=len(v)//3,faces=len(f)//3,points=a,triangles=b))
    print(name,len(summary[name]),sum(x['vertices'] for x in summary[name]),sum(x['faces'] for x in summary[name]),flush=True)
(BASE/'stage/rig_mesh.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
