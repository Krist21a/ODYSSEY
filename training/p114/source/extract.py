"""Read frozen P1.13 traces unmodified; sample even physics-control ticks at 25 Hz."""
from pathlib import Path
import sys,hashlib,json,xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
OUT=Path(__file__).resolve().parent
TRAIN=OUT.parents[1]
sys.path.insert(0,str(TRAIN))
from g1_env import G1Env,ASSET
P=TRAIN/'p113'; MAIN=P/'run/eval'; ALT=P/'film/transfer'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def visual():
    tree=ET.parse(ASSET/'g1.xml')
    files={q.get('name',Path(q.get('file')).stem):q.get('file') for q in tree.findall('asset/mesh')}
    links=[]
    for b in tree.findall('.//worldbody//body'):
        for g in b.findall("geom[@class='visual']"):
            assert g.get('quat','1 0 0 0')=='1 0 0 0'
            tag=g.get('mesh')
            links.append([b.get('name'),tag,files[tag],g.get('material','metal'),np.fromstring(g.get('pos','0 0 0'),sep=' ').tolist()])
    assert len(links)==35
    return links
CUTS=[('hall',75,175,9760000,'transfer',40),('inspection',175,275,9133012,'p113',24),
      ('recovery',275,475,9113019,'p113',0),('overlook',475,650,9143002,'p113',46)]
def build():
    env=G1Env();m,d=env.model,env.data
    links=visual();ids=[m.body(v[0]).id for v in links];offset=np.asarray([v[4] for v in links])
    info=dict(frame_rate=25,physics_dt_s=.002,control_dt_s=.02,frames=700,xml_sha256=sha(ASSET/'g1.xml'),
      p113_lock_sha256=sha(P/'run/lock.json'),p113_gains_sha256=sha(P/'run/frozen.npz'),
      reference_sha256=sha(P/'run/reference.npz'),transfer_choice_sha256=sha(P/'weight13/choice.json'),
      no_robot=[[0,74],[650,699]],cuts=[])
    values=dict(body=np.zeros((700,35,7)),seed=np.zeros(700,int),tick=np.zeros(700,int))
    steps=[]
    for label,a,b,seed,name,start in CUTS:
        base=MAIN if name=='p113' else ALT
        path=base/'traces'/f'{seed}_{name}.npz'
        row=next(x for x in read(base/'episodes.json') if x['family']==name and x['seed']==seed)
        file_sha=sha(path)
        if base==MAIN:
            assert file_sha==next(v for v in read(base/'reproduction.json') if v['path']==path.name)['sha256']
        else:
            assert row['hash']==next(v for v in read(P/'weight13/validation.json')['rows'] if v['seed']==seed and v['id']==1)['hash']
        with np.load(path,allow_pickle=False) as z:raw=dict(z)
        key=hashlib.sha256(b''.join(raw[k].tobytes() for k in ['qpos','qvel','ctrl'])).hexdigest()
        assert key==row['hash'] and str(raw['policy'])==name and row['precise'] and not raw['terminated']
        spec=json.loads(str(raw['scenario']))
        assert spec['terrain']=='flat' and not spec.get('slope') and spec['g']==9.81 and spec['seed']==seed
        sample=np.arange(start,start+2*(b-a),2);out=slice(a,b)
        np.testing.assert_allclose(raw['time'][sample],sample*.02,atol=1.e-10)
        values['seed'][out]=seed;values['tick'][out]=sample
        for k in ('qpos','qvel','ctrl','push','load','feet','contact','com','low','cmd','cue','time','track','angmom'):
            t=raw[k][sample]
            if k not in values:values[k]=np.zeros((700,*t.shape[1:]),dtype=t.dtype)
            values[k][out]=t
        fmax=0.;coerr=0.
        for f,k in enumerate(sample,a):
            d.qpos[:]=raw['qpos'][k]; d.qvel[:]=raw['qvel'][k]
            mj.mj_fwdPosition(m,d)
            x=d.xpos[ids]+np.einsum('nij,nj->ni',d.xmat[ids].reshape(-1,3,3),offset)
            values['body'][f]=np.column_stack([x,d.xquat[ids]])
            foot=d.geom_xpos[env._feet].mean(1);foot[:,2]-=.005
            fmax=max(fmax,float(np.max(abs(foot-raw['feet'][k]))));coerr=max(coerr,float(np.max(abs(d.subtree_com[1]-raw['com'][k]))))
        assert fmax<1.e-8 and coerr<1.e-8
        def frame(t):return (int(t)-start)*.5+a
        ct=raw['contact']
        for t,j in np.argwhere((~ct[:-4])&(~ct[1:-3])&(~ct[2:-2])&ct[3:-1]&ct[4:]):
            t=int(t+3);j=int(j)
            if a<=frame(t)<b:
                steps.append(dict(frame=frame(t),side=j,load=float(raw['load'][t:t+4,j].max()),tick=t,seed=seed,point=raw['feet'][t,j].tolist()))
        pushes=[]
        for t,impulse,angle in spec['pulses']:
            j=raw['push'][t+1:t+6].sum(0)*.02
            assert abs(np.linalg.norm(j)-impulse)<1.e-8
            pushes.append(dict(start_frame=frame(t),end_frame_exclusive=frame(t+5),duration_s=.10,impulse_Ns=impulse,direction_degrees=angle,force_N=raw['push'][t+1].tolist()))
        span=slice(start,int(sample[-1])+1)
        root=raw['track'][sample][:,[0,1,2,3]]
        entry=dict(shot=label,first=a,last=b-1,seed=seed,policy=name,trace=path.relative_to(TRAIN).as_posix(),file_sha256=file_sha,
            motion_sha256=key,first_tick=start,last_tick=int(sample[-1]),first_time_s=start*.02,last_time_s=float(sample[-1]*.02),
            root_xyz_yaw_start=root[0].tolist(),root_xyz_yaw_end=root[-1].tolist(),pushes=pushes,scenario=spec,
            full_episode={k:row[k] for k in ('alive','reason','precise','error_cm','step_adjusted','step_foot','step_kind','step_t','step_world_cm','step_delay_s','recovery_s','step_resumed') if k in row},
            fk_foot_error_m=fmax,fk_com_error_m=coerr,min_foot_clearance_mm=float(1000*raw['low'][span].min()),
            slip_mm=float(1000*raw['track'][start+1:sample[-1]+1,9].sum()))
        info['cuts'].append(entry)
        print(label,entry['first'],entry['last'],root[[0,-1]].round(4),entry['min_foot_clearance_mm'],entry['slip_mm'],flush=True)
    assert np.count_nonzero(values['seed'])==575
    np.savez_compressed(OUT/'takes.npz',**values,links=json.dumps(links,ensure_ascii=False))
    write(OUT/'steps.json',steps)
    info['step_count']=len(steps)
    info['npz_sha256']=sha(OUT/'takes.npz')
    write(OUT/'manifest.json',info)
    print(len(steps),'landings',info['npz_sha256'])
if __name__=='__main__':build()
