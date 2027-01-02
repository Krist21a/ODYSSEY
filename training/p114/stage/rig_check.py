"""Verify the actual Blender XYZ and orientation against the original P1.13 exports on CPU."""
from pathlib import Path
import sys,hashlib,math,json
from xml.etree import ElementTree
sys.path.insert(0,str(Path(__file__).parent))
from rig114 import *

def rot(q):
    a,b,c,d=q
    return np.array([[1-2*(c*c+d*d),2*(b*c-a*d),2*(b*d+a*c)],
                     [2*(b*c+a*d),1-2*(b*b+d*d),2*(c*d-a*b)],
                     [2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)]])
def load_vertices(o):
    v=np.empty(3*len(o.data.vertices),np.float32)
    o.data.vertices.foreach_get('co',v)
    return v.reshape(-1,3).astype(np.float64)
def main():
    with np.load(BASE/'source/takes.npz') as z:
        feet=z['feet'];low=z['low'];ct=z['contact']
        body=z['body'];links=json.loads(str(z['links']))
    path=BASE/'shot/camera.json'
    rows=json.loads(path.read_text(encoding='utf8'))['frames']
    stats=dict(camera_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),samples=0,peak_position_m=0.,peak_rotation_element=0.,peak_foot_m=0.,peak_z_m=0.,shots=[])
    tree=ElementTree.parse(ASSETS.parent/'g1.xml')
    for scene,shots in [('Receiver',[(75,175),(175,275),(275,475)]),('Solitude',[(475,650)])]:
        bpy.ops.wm.open_mainfile(filepath=str(ASSETS.parents[2]/'blender'/(scene+'.blend')),load_ui=False)
        if '--rebuild' in sys.argv:
            rig=build()
            old=[o for c in bpy.data.collections if 'Unitree G1' in c.name and 'stand' in c.name for o in c.objects]
            assert len(old)==35 and all(o.hide_render for o in old)
            stats['rig']='rig114'
        else:
            import standin
            rig=standin.build()
            stats['rig']='standin'
        assert len(rig.objects)==35
        np.testing.assert_allclose(rig.body[75:650],body[75:650],atol=1.e-9)
        assert all(not o.hide_render and o.parent==None for o in rig.objects)
        data=[]
        for side in ('left','right'):
            name=side+'_ankle_roll_link'
            idx=next(j for j,link in enumerate(links) if link[1]==name)
            pts=np.array([np.fromstring(g.get('pos'),sep=' ') for g in tree.findall('.//body[@name="'+name+'"]/geom[@class="foot"]')])
            data.append((idx,load_vertices(rig.objects[idx]),pts))
        for start,end in shots:
            align=rows[start]
            u=align['yaw'];A=rot((math.cos(u*.5),0.,0.,math.sin(u*.5)))
            O=np.array(align['origin'])
            foot_stats=[]
            for f in range(start,end):
                assert rows[f]['yaw']==u and rows[f]['origin']==align['origin']
                rig.set(f,O,u)
                for ob,pose in zip(rig.objects,body[f]):
                    P=np.array(ob.location[:]);M=rot(np.array(ob.rotation_quaternion[:]))
                    stats['peak_position_m']=max(stats['peak_position_m'],float(np.max(abs(P-(A@pose[:3]+O)))))
                    stats['peak_rotation_element']=max(stats['peak_rotation_element'],float(np.max(abs(M-A@rot(pose[3:])))))
                    stats['samples']+=1
                for j,(idx,v,pts) in enumerate(data):
                    ob=rig.objects[idx]
                    P=np.array(ob.location[:]);M=rot(np.array(ob.rotation_quaternion[:]))
                    points=pts@M.T+P
                    points[:,2]-=.005
                    stats['peak_foot_m']=max(stats['peak_foot_m'],float(np.max(abs(points.mean(0)-(A@feet[f,j]+O)))))
                    stats['peak_z_m']=max(stats['peak_z_m'],float(abs(points[:,2].min()-(O[2]+low[f,j]))))
                    if ct[f,j]:foot_stats.append([f,j,points[:,2].min()-O[2],np.min(v@M[2])+P[2]-O[2]])
            arr=np.array(foot_stats)
            gap=arr[:,3]-arr[:,2]
            st=dict(start=start,last=end-1,contact_samples=len(arr),physics_floor_min_mm=float(arr[:,2].min()*1000),visual_floor_min_mm=float(arr[:,3].min()*1000),
                    visual_minus_contact_mm=[float(v) for v in 1000*np.quantile(gap,[0,.5,1])])
            stats['shots'].append(st);print(st,flush=True)
    assert stats['samples']==575*35 and max(stats[n] for n in stats if n.startswith('peak_'))<1.e-5
    out='rig_rebuild.json' if '--rebuild' in sys.argv else 'rig_registration.json'
    (BASE/'stage'/out).write_text(json.dumps(stats,indent=2),encoding='utf8')
    print({k:v for k,v in stats.items() if k!='shots'},flush=True)
if __name__=='__main__':main()
