"""Check the saved Blender animation and compare every projected pivot to ideal continuous coordinates."""
from pathlib import Path
import sys,math,json,hashlib
sys.path.insert(0,str(Path(__file__).parent))
from rig_check import rot
from rig114 import BASE,bpy,np

def normalize(v):
    return v/np.linalg.norm(v)

path=BASE/'shot/camera.json'
plan=json.loads(path.read_text('utf8'))
frames=plan['frames']
w,h=plan['width'],plan['height']
with np.load(BASE/'source/takes.npz') as z:
    poses=z['body']
    parts=[name for _,name,*_ in json.loads(str(z['links']))]
report={'camera_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'sets':{}}
for scene,lo,hi in [('Receiver',75,475),('Solitude',475,650)]:
    baked=BASE/'shot'/f'LastShift_{scene}.blend'
    bpy.ops.wm.open_mainfile(filepath=str(baked),load_ui=False)
    s=bpy.context.scene
    assert (s.frame_start,s.frame_end)==(lo+1,hi)
    col=next(c for c in bpy.data.collections if c.name.startswith('00 '))
    assert len(col.objects)==len(parts)==35
    obs=[col.objects[k] for k in parts]
    assert not col.hide_render and all(not ob.hide_render for ob in obs)
    peaks=np.zeros(3)
    sweep=0.0
    for f in range(lo,hi):
        s.frame_set(f+1)
        a=frames[f]
        assert a['scene']==scene
        theta=.5*a['yaw']
        A=rot((math.cos(theta),0,0,math.sin(theta)))
        P=poses[f,:,:3]
        world=np.array([np.array(ob.matrix_world) for ob in obs])
        delta=world[:,:3,3]-(P@A.T+np.asarray(a['origin']))
        R=np.array([rot(q) for q in poses[f,:,3:]])
        rot_delta=world[:,:3,:3]-A@R
        # Original simulation view uses a camera targeting look with a world up vector.
        eye=np.array(a['eye'])
        ahead=normalize(np.array(a['look'])-eye)
        right=normalize(np.cross(ahead,a['up']))
        up=np.cross(right,ahead)
        pixels=h*.5/math.tan(math.radians(a['vfov'])*.5)
        Pview=(P-eye)@np.stack([right,up,ahead]).T
        ideal=Pview[:,:2]*pixels/Pview[:,2,None]
        c=s.camera
        matrix=np.asarray(c.matrix_world)
        visible=(world[:,:3,3]-matrix[:3,3])@matrix[:3,:3]
        lens=w*c.data.lens/c.data.sensor_width
        actual=-visible[:,:2]*lens/visible[:,2,None]
        error=float(np.linalg.norm(actual-ideal,axis=1).max())
        peaks=np.maximum(peaks,[abs(delta).max(),abs(rot_delta).max(),error])
        if 275<=f<475:sweep=max(sweep,error)
    stats=dict(sha256=hashlib.sha256(baked.read_bytes()).hexdigest(),samples=(hi-lo)*len(parts),max_position_mm=1000*peaks[0],max_basis_error=peaks[1],max_pivot_pixel_error=peaks[2],reveal_max_pivot_pixel_error=(sweep if scene=='Receiver' else None))
    print(scene,stats,flush=True)
    report['sets'][scene]=stats
(BASE/'stage/rig_baked.json').write_text(json.dumps(report,indent=2),encoding='utf8')
assert all(s['max_position_mm']<.01 and s['max_basis_error']<1.e-5 and s['max_pivot_pixel_error']<.05 for s in report['sets'].values())
