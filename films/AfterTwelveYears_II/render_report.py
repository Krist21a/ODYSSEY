from layout import *
import re
from PIL import Image
txt=(F/'masterplates.log').read_bytes()
txt=txt.decode('utf16' if txt[:2]==b'\xff\xfe' else 'utf8',errors='ignore')
rows=re.findall(r'FINISHED (\d+) ([0-9.]+) *(\d*)',txt)
assert sorted(int(i) for i,t,m in rows)==list(range(80,740)),len(rows)
assert len(list((F/'plates').glob('*.png')))==740
assert not [f for f in read('fit.json')['overlaps'] if 'Traction strip' not in f and 'Ribbed elastomer' not in f]
checks=read(F/'raw.json')['checks']
assert len(checks)==73
m=dict(film_plates=740,cycles_frames=len(rows),intro_reuse=80,raw_rendered=len(checks),
       projection_px=max(max(x['robot_max_px'],x['fixture_max_px']) for x in checks),
       seconds_median=np.median([float(t) for _,t,_ in rows]),seconds_sum=sum(float(t) for _,t,_ in rows),
       gpu_total_sampled_mib={i:int(g) for i,_,g in rows if g})
save(F/'render_check.json',m);print(m)
