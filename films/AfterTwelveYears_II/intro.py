"""Reuse only the unchanged 80-frame foot-level shot from the first edition."""
from layout import *
import shutil
src=F.parent/'AfterTwelveYears'
with np.load(src/'rig.npz') as old,np.load(F/'rig.npz') as new:
    for k in ('step','qpos','qvel','poses'):assert np.array_equal(old[k][:80],new[k][:80])
assert read(src/'plan.json')['frames'][:80]==read(F/'plan.json')['frames'][:80]
out=F/'plates';out.mkdir(exist_ok=True)
frames={}
for i in range(80):
    p=src/'renders'/f'{i:04}.png'
    if not (out/p.name).exists():shutil.copyfile(p,out/p.name)
    assert sha(p)==sha(out/p.name)
    frames[p.name]=sha(p)
save(F/'intro.json',frames)
