import bpy,numpy as np,json
from pathlib import Path
F=Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(F/'AfterTwelveYears.blend'),load_ui=False)
scene=bpy.context.scene
root=np.array(json.loads((F/'layout.json').read_text())['origin'])
o=bpy.data.objects['right_rubber_hand'];v=np.array([p.co for p in o.data.vertices])
for i in range(367,375):
    scene.frame_set(i+1)
    m=np.array(o.matrix_world)
    w=v@m[:3,:3].T+(m[:3,3]-root)
    print(i,[(h,round(float(np.max(w[(w[:,2]>=h)&(w[:,2]<=u),0],initial=-1)),5)) for h,u in [(.56,.72),(.72,.765),(.764,.806),(.806,.812)]])
