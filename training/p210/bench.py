from first import *
from locomotion203 import load_world, mj, fall
s=case_list()[-1]
for locked in [False,True]:
  a=np.load(here/'run/normal.npz')
  m,d,mon,feet,x,y=load_world(dict(s,locked=locked))
  for i,c in enumerate(a['ctrl'][1:],1):
    d.ctrl[:]=c
    mj.mj_step(m,d,nstep=10);mj.mj_fwdPosition(m,d)
    if i%100==0 or i in [570,580,590,600,610,630,640,670]:print(i,'error',np.max(abs(d.qpos[:36]-a['qpos'][i,:36])),d.qpos[:3],d.qpos[37])
    if fall(d.qpos):print('fell',i);break
