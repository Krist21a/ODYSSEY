from pathlib import Path
import sys,json,numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'p18/rawhuman'))
from extract import read_clip
if __name__=='__main__':
 for p in sorted((P/'human').glob('*.bvh')):
    a,m=read_clip(p)
    np.savez_compressed(p.with_suffix('.npz'),**a)
    p.with_suffix('.json').write_text(json.dumps(m,indent=2))
    print(m['id'],len(a['time']),a['names'])
    print(np.column_stack([a['time'],a['root'][:,:3],a['world'][:,13,2],a['world'][:,16,2],a['local'][:,16,0],a['yaw']])[::48].round(2)[:23])
