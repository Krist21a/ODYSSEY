"""Raw MuJoCo view. The same free G1, hinge geometry, states, time and vertical field of view."""
from export import *
from PIL import Image
import argparse
def run():
    p=argparse.ArgumentParser();p.add_argument('frames',type=int,nargs='*')
    keys=p.parse_args().frames
    out=F/'raw';out.mkdir(exist_ok=True)
    cfg,x,y,m,d=world();opt=read(F/'plan.json')
    m.vis.global_.offwidth=W;m.vis.global_.offheight=H
    m.vis.quality.offsamples=4;m.vis.quality.shadowsize=1536
    m.vis.map.fogstart=1.75;m.vis.map.fogend=5.
    m.vis.headlight.ambient[:]=(.36,.36,.38)
    m.vis.headlight.diffuse[:]=(.39,.387,.39)
    m.geom_rgba[m.geom('floor').id]=(.13,.16,.22,1.)
    bulbs=[m.geom('cab_lamp_'+str(j)).id for j in range(4)]
    with np.load(F/'take.npz') as z:
        q=z['qpos'];v=z['qvel'];on=z['power2'][:,1]
    with np.load(F/'rig.npz') as z:pts=np.concatenate([z['body'],z['props']],axis=1)
    rows=[]
    def unit(x):return x/np.linalg.norm(x)
    with mj.Renderer(m,height=H,width=W) as r:
        for f in (keys or range(293,378)):
            row=opt['frames'][f];eye=np.asarray(row['eye']);a=unit(np.asarray(row['look'])-eye)
            side=unit(np.cross(a,row['up']));up=np.cross(side,a)
            d.qpos[:]=q[2*f];d.qvel[:]=v[2*f];mj.mj_fwdPosition(m,d)
            if on[20*f]:m.geom_rgba[bulbs]=[1.,.69,.13,1.]
            else:m.geom_rgba[bulbs]=[.14,.21,.23,1.]
            cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.distance=1.3;cam.lookat[:]=row['look']
            r.update_scene(d,cam)
            for c in r.scene.camera:
                c.pos[:]=eye;c.forward[:]=a;c.up[:]=up
                c.orthographic=0;c.frustum_center=0.;c.frustum_width=0.
                c.frustum_near=.025;c.frustum_far=60.;c.frustum_top=.025*math.tan(math.radians(row['vfov']*.5));c.frustum_bottom=-c.frustum_top
            path=F/'preview'/f'{f:04d}.json'
            if path.is_file():
                c=r.scene.camera[0];delta=pts[f,:,:3]-c.pos
                fw=unit(c.forward.astype(float));rt=unit(np.cross(fw,c.up));up=np.cross(rt,fw)
                xy=(delta@np.column_stack([rt,-up]))*(H/2*c.frustum_near/c.frustum_top)/(delta@fw)[:,None]+[W/2,H/2]
                ref=np.array(read(path));ref=np.stack([W*ref[:,0],H*(1-ref[:,1])],1)
                diff=np.linalg.norm(ref-xy,axis=1)
                rows.append(dict(f=f,robot_max_px=float(diff[:35].max()),fixture_max_px=float(diff[35:].max())))
                assert diff.max()<.1,rows[-1]
            Image.fromarray(r.render()).save(out/f'{f:04d}.png',compress_level=2)
    summary=dict(frames=keys or list(range(293,378)),checks=rows,source=sha(F/'take.npz'),plan=sha(F/'plan.json'))
    print('Alignment',rows,flush=True)
    (F/('test_raw.json' if keys else 'raw.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':run()
