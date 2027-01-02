"""Compare saved Blender object projections with unlocked MuJoCo GL camera projections in active pixels."""
from raw import *
def compare():
    base=OUT.parent/'shot';src=base/'camera.json'
    views=read(src);s=mj.MjvScene()
    checks=dict(camera_sha256=sha(src),takes_sha256=sha(OUT/'takes.npz'),width=W,height=H,samples=[])
    with np.load(OUT/'takes.npz') as t:
        body=t['body'];tags=json.loads(str(t['links']))
    for i in [309,419,332]:
        path=base/'preview'/f'{i:04d}.json'
        data=np.asarray(read(path))
        assert data.shape==(35,3)
        blender=np.column_stack([data[:,0]*W,(1.-data[:,1])*H])
        cfg=views['frames'][i]
        camera(cfg,s)
        cg=s.camera[0]
        pred=project(body[i,:,:3],cg.pos.astype(float),unit(cg.forward.astype(float)),cg.up.astype(float),H*.5*cg.frustum_near/cg.frustum_top)
        err=np.linalg.norm(pred-blender,axis=1)
        row=dict(frame=i,blender_project_sha256=sha(path),max_error_px=float(err.max()),rms_error_px=float(np.sqrt(np.mean(err**2))),
                 links=[dict(mesh=x[1],gl_xy=pred[j].tolist(),blender_xy=blender[j].tolist(),norm_px=float(err[j])) for j,x in enumerate(tags)])
        print(i,row['max_error_px'],row['rms_error_px'])
        checks['samples'].append(row)
    checks['max_error_px']=max(k['max_error_px'] for k in checks['samples'])
    if checks['max_error_px']>.1:raise ValueError('Different samples or camera versions')
    write(OUT/'reprojection.json',checks)
if __name__=='__main__':compare()
