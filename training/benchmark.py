"""Warm-start timing only. No policy and no parameter updates."""
import json, os, sys, time, platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import mujoco as mj
os.chdir(Path(__file__).resolve().parent)
def run():
    packages={}
    for k in ['numpy','torch','mujoco','gymnasium']:
        try: packages[k]=version(k)
        except PackageNotFoundError:packages[k]=None
    model=mj.MjModel.from_xml_path('../ASTERIA/assets/unitree_g1/g1.xml')
    print(model.nq,model.nv,model.nu,model.opt.timestep, [model.actuator(i).name for i in range(model.nu)])
    assert model.opt.timestep==.002 and model.nq==36 and model.nu==29
    # A fresh floor is a world geom, no joints or robot properties change.
    import xml.etree.ElementTree as et
    file=Path('../ASTERIA/assets/unitree_g1/g1.xml')
    tree=et.parse(file)
    tree.find('compiler').attrib.pop('meshdir',None)
    et.SubElement(tree.find('worldbody'),'geom',type='plane',size='0 0 .15')
    m=mj.MjModel.from_xml_string(et.tostring(tree.getroot(),encoding='unicode'),assets={i.name:i.read_bytes() for i in (file.parent/'assets').glob('*.STL')})
    counts=[1,2,4,8,12]
    result={}
    for k in counts:
        ds=[mj.MjData(m) for j in range(k)]
        for d in ds:mj.mj_resetDataKeyframe(m,d,0)
        def step(d):
            mj.mj_step(m,d,nstep=10)
        with ThreadPoolExecutor(k) as pool:
            def tick():
                if k>1:list(pool.map(step,ds))
                else:step(ds[0])
            for _ in range(15):tick()
            t=time.perf_counter()
            for _ in range(180):tick()
            sps=k*180/(time.perf_counter()-t)
        print(k,round(sps),'steps/s',flush=True)
        result[k]=sps
    summary=dict(packages=packages,python=sys.version,system=platform.platform(),logical_cpu=os.cpu_count(),ctrl_dt=.02,synchronous_floor_steps_per_second=result)
    Path('timing.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':run()
