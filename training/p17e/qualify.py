"""Freeze the best smooth gait and two stop ablations before examining held-out trials."""
from choose import *
import policy17e
def main():
    frozen=RUN/'policies'
    stages=RUN/'dev/panel'
    data=load(stages/'rows.json')
    checks=[]
    for label,fn in [('guard','best.npy'),('guard_mean','mean.npy')]:
        z=np.load(RUN/'guard'/fn)
        file=frozen/(label+'.npz')
        if file.exists():raise FileExistsError(file)
        np.savez(file,family='guard',values=z,stop='trim')
        checks+=[(label,g,s) for g,s in envs()]
    with ProcessPoolExecutor(9) as pool:
        data.extend(list(pool.map(task,checks)))
    out=RUN/'dev/selection'
    save(out/'rows.json',data)
    quality=rank(data)
    # The user requested human-like motion. Reject candidates that retained rapid
    # marching, deep crouch or large joint accelerations, even if good at stopping.
    eligible=[k for k,v in quality.items() if v['cadence']<=185 and v['knee']<=22 and v['rms']<=10.5]
    winner=max(eligible,key=lambda k:quality[k]['score'])
    print('selected',winner)
    save(out/'rank.json',dict(results=quality,eligible=eligible,selected=winner))
    family,z,mode=policy17e.frozen(winner)
    for tag,key in [('selected','trim'),('raw','raw'),('transient','transient'),('no_observer','no_observer')]:
        if tag=='no_observer' and family!='guard':continue
        path=frozen/(tag+'.npz')
        if path.exists():raise FileExistsError(path)
        np.savez(path,family=family,values=z,stop=key)
    tests=[HERE/'protocol.py',HERE/'measures.py',HERE/'sim17e.py',HERE/'policy17e.py',
        HERE/'guard.py',HERE/'combo.py',HERE/'flow.py',HERE/'rhythm.py',HERE/'rhythm_blend.py',
        HERE/'stopper.py',HERE/'stoptrim.py',RUN/'observer/weights.npy',RUN/'flow/best.npy',
        RUN/'combo/best.npy',RUN/'dev/first/flow.npy',HERE/'work_stop/stage1/best.npy',
        HERE/'work_stop/best.npy',HERE/'work_stop/trim.npy',TRAIN/'p17/run/mixed/best.npy',
        TRAIN/'p16/run/stride/best.npy',TRAIN/'p16/run/turn/best.npy',ROOT/'ASTERIA/assets/unitree_g1/g1.xml',
        TRAIN/'p17/reflex.py',TRAIN/'p17/field.py',TRAIN/'p17/lab.py',TRAIN/'p16/cadence.py',TRAIN/'p16/move.py',
        TRAIN/'g1_env.py',*sorted(frozen.glob('*.npz'))]
    save(frozen/'frozen.json',dict(selected=winner,hashes={
        f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in tests}))
if __name__=='__main__':main()
