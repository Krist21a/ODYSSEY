"""Convert the independently cited CMU 104_13 from the same source as P1.8."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
home=Path(__file__).resolve().parent
raw=home.parent/'p18/rawhuman'
sys.path.insert(0,str(raw))
from extract import read_clip
file=home/'104_13.bvh'
assert sha256(file.read_bytes()).hexdigest()=='05b4bd8bbe394c1e5a04bce761e7069dc2066d1eb5ac0a472d3415df42321b37'
clip,report=read_clip(file)
report['title']=next(line for line in (raw/'cmu-mocap-index-text.txt').read_text(encoding='latin1').splitlines() if line.startswith('104_13'))
report['credit']=json.loads((raw/'records.json').read_text(encoding='utf8'))['credit']
report['purpose']='Visual reference for a stumble during gait. No matched push, no force labels, excluded from training, policy selection and scoring.'
assert report['count']==550 and report['rate_hz']==120.
np.savez_compressed(home/'104_13.npz',**clip)
w=clip['world'];u=w[:,9]-w[:,0]
angle=np.rad2deg(np.arctan2(np.linalg.norm(u[:,:2],axis=1),u[:,2]))
print(report)
print('peak trunk inclination',angle.max(),'at',np.argmax(angle)/120)
report['trunk_deg_max']=angle.max().item();report['trunk_peak_s']=np.argmax(angle).item()/120.
report['converted_sha256']=sha256((home/'104_13.npz').read_bytes()).hexdigest()
(home/'104_13.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
