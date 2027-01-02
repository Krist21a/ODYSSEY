"""Compare independently rendered baked frames with scene builder output."""
from layout import *
from PIL import Image
import re
results=[]
for i in [365,396,484,556]:
    x=np.asarray(Image.open(F/'plates'/f'{i:04}.png').convert('RGB'),float)
    y=np.asarray(Image.open(F/'rerender'/f'{i:04}.png').convert('RGB'),float)
    assert x.shape==y.shape==(804,1920,3)
    mae=np.abs(x-y).mean()
    results.append(dict(i=i,mean_abs_code_difference=mae,percentile99_abs=np.percentile(abs(x-y),99),min_rgb=y.mean((0,1)),source_mean=x.mean((0,1))))
print(results)
log=(F/'masterplates.log').read_bytes()
txt=log.decode('utf16' if log[:2]==b'\xff\xfe' else 'utf8',errors='ignore')
records=re.findall(r'FINISHED (\d+) ([0-9.]+) *(\d*)',txt)
print('log rows',len(records))
info=dict(baked_test=results,frames_rendered=len(records),film_plates=len(list((F/'plates').glob('*.png'))),raw_plates=len(list((F/'raw').glob('*.png'))),renderer='Blender 4.5.18 / Cycles OptiX / 4–5 samples / denoise / 1920 x 804')
if records:
    info.update(seconds_median=np.median([float(t) for _,t,_ in records]),seconds_sum=sum(float(t) for _,t,_ in records),gpu_total_sampled_mib={i:int(m) for i,_,m in records if m})
save(F/'baked_proof.json',info)
assert max(x['mean_abs_code_difference'] for x in results)<2.
