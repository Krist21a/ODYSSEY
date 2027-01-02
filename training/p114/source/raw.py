"""Exact qpos MuJoCo replay under the common rectilinear camera. No optical flow or pose changes."""
from extract import *
from PIL import Image
import math,time,argparse
sys.path.insert(0,str(TRAIN/'p17e'))
import cinema_stage as stage
W,H=1920,804
stage.W,stage.H=W,H
def unit(x):return x/np.linalg.norm(x)
def camera(spec,scene):
    eye=np.asarray(spec['eye']);look=np.asarray(spec['look'])
    fw=unit(look-eye);up=unit(np.cross(np.cross(fw,spec['up']),fw))
    top=.03*math.tan(math.radians(spec['vfov'])*.5)
    for c in scene.camera:
        c.pos[:]=eye;c.forward[:]=fw;c.up[:]=up
        c.orthographic=0;c.frustum_center=0.;c.frustum_width=0.
        c.frustum_near=.03;c.frustum_far=36.
        c.frustum_top=top;c.frustum_bottom=-top
    return eye,look,fw,up
def project(p,eye,fw,up,focal):
    delta=p-eye
    right=unit(np.cross(fw,up));top=np.cross(right,fw)
    return (delta@np.column_stack([right,-top]))*focal/(delta@fw)[:,None]+[W/2,H/2]
def main(frames):
    path=OUT.parent/'shot/camera.json';views=read(path)
    assert (views['width'],views['height'])==(W,H)
    shots=views['frames']
    dest=OUT/'raw';dest.mkdir(exist_ok=True)
    with np.load(OUT/'takes.npz') as src:
        q=src['qpos'];v=src['qvel'];body=src['body'];links=json.loads(str(src['links']))
    t=stage.Stage();m,d=t.model,t.d
    t.model.vis.map.fogstart=1.62
    target_ids=[m.body(k).id for k,*_ in links]
    offset=np.array([r[4] for r in links])
    tic=time.perf_counter();worst=0.
    try:
        for j,f in enumerate(frames):
            assert 275<=f<475
            cfg=shots[f];assert cfg['f']==f
            eye,look=map(np.asarray,(cfg['eye'],cfg['look']))
            d.qpos[:]=q[f];d.qvel[:]=v[f];mj.mj_fwdPosition(m,d)
            x=d.xpos[target_ids]+np.einsum('nij,nj->ni',d.xmat[target_ids].reshape(-1,3,3),offset)
            np.testing.assert_allclose(x,body[f,:,:3],atol=1.e-10)
            c=t.cam;fw=unit(look-eye);c.lookat[:]=look;c.distance=np.linalg.norm(look-eye)
            c.azimuth=math.degrees(math.atan2(fw[1],fw[0]));c.elevation=math.degrees(math.asin(fw[2]))
            t.r.update_scene(d,c,scene_option=t.opt)
            t.floor(dict(solids=[],course=[],goals=[]),c)
            eye,look,fw,up=camera(cfg,t.s)
            cg=t.s.camera[0]
            p=project(x,eye,fw,up,H*.5/math.tan(math.radians(cfg['vfov'])*.5))
            pc=project(x,cg.pos.astype(float),unit(cg.forward.astype(float)),cg.up.astype(float),H*.5*cg.frustum_near/cg.frustum_top)
            diff=float(np.max(np.abs(p-pc)));worst=max(worst,diff)
            assert diff<.001
            pixels=t.r.render()
            Image.fromarray(pixels).save(dest/f'{f:04d}.png',compress_level=2)
            if j==0 or (j+1)%20==0 or j+1==len(frames):print(j+1,f,'elapsed',round(time.perf_counter()-tic,2),flush=True)
    finally:t.r.close()
    meta=dict(frames=frames,camera_sha256=sha(path),source_sha256=sha(OUT/'takes.npz'),max_gl_reprojection_error_px=worst,renderer='MuJoCo '+mj.__version__,width=W,height=H)
    write(OUT/('raw_check.json' if len(frames)==130 else 'raw_sample.json'),meta)
    print('GL calibration maximum error',worst,'pixels')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('frames',nargs='*',type=int)
    main(p.parse_args().frames or list(range(300,430)))
