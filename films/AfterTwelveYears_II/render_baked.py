"""Portable Cycles renderer for the baked edit. Frame i in the film is Blender frame i+1."""
from pathlib import Path
import bpy,sys,os
F=Path(__file__).resolve().parent
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
bpy.ops.wm.open_mainfile(filepath=str(F/'AfterTwelveYears.blend'),load_ui=False)
s=bpy.context.scene
prefs=bpy.context.preferences.addons['cycles'].preferences
try:
    prefs.compute_device_type='OPTIX'
    prefs.get_devices()
    for d in prefs.devices:d.use=d.type=='OPTIX'
    if not any(d.use for d in prefs.devices):raise RuntimeError('No OptiX device')
    s.cycles.device='GPU'
except Exception:
    s.cycles.device='CPU';s.cycles.denoiser='OPENIMAGEDENOISE'
out=F/'rerender'
out.mkdir(exist_ok=True)
for i in (map(int,args) if args else range(740)):
    assert 0<=i<740
    path=out/f'{i:04d}.png'
    if path.exists():continue
    s.cycles.samples=5 if 307<=i<585 else 4
    s.frame_set(i+1)
    tmp=path.with_suffix('.part.png')
    s.render.filepath=str(tmp)
    bpy.ops.render.render(write_still=True)
    os.replace(tmp,path)
