"""Bake recorded G1 visuals at 50 Hz without altering the simulated state or timing."""
import xml.etree.ElementTree as ET
from core112 import *
from g1_env import G1Env, ASSET
from field import layout

# seed, chapter title, preferred display yaw (radians), snapshot control tick.
SCENES=[
    (8212025,'转向中受推，左手换右手',-.46,114),
    (8232000,'七段手势与中停重启',-.83,297),
    (8222009,'三次受推，继续原任务',-1.19,493),
    (8252011,'沿 3.5° 下坡行走时受推',-.28,129),
    (8262007,'穿过三块不同高度的凸起',-.60,144),
    (8222021,'连续受推的失衡反例',-1.11,369),
]

def framing(points,preferred):
    # Rotate each complete view equally on all three lanes, without centering individual falls.
    # Fit all physical contacts first. Looking diagonally into a long route reduces overlaps.
    angles=np.r_[preferred,np.linspace(-1.54,1.54,155)]
    cost=1.e9
    for th in angles:
        c,d=math.cos(th),math.sin(th)
        axes=np.array([[c,-d],[d,c]])
        p=points@axes.T
        lo=p.min(axis=0);hi=p.max(axis=0);width,height=hi-lo
        score=abs(preferred-th)+90*max(width-1.55,0.)+12*max(height-2.86,0.)
        if score<cost:
            cost=score;best=(float(th),(-.5*(lo+hi)@axes).tolist(),float(width))
    return best

def extract(folder):
    src=ET.parse(ASSET/'g1.xml')
    paths={v.get('name',Path(v.get('file')).stem):v.get('file') for v in src.findall('asset/mesh')}
    links=[]
    for body in src.findall('.//worldbody//body'):
        for geom in body.findall("geom[@class='visual']"):
            assert geom.get('quat','1 0 0 0')=='1 0 0 0'
            tag=geom.get('mesh')
            links.append([body.get('name'),tag,paths[tag],geom.get('material','metal'),
                          np.fromstring(geom.get('pos','0 0 0'),sep=' ').tolist()])
    assert len(links)==35 and len(SCENES)==6
    mapping={(r['seed'],r['family']):r for r in load(folder/'episodes.json')}
    originals={s['seed']:s for g,kind,s in load(folder/'specs.json')}
    env=G1Env()
    m,d=env.model,env.data
    ids=[m.body(v[0]).id for v in links];offset=np.array([v[4] for v in links])
    J=np.empty((3,m.nv))
    feet=m.geom_bodyid[env._feet];markers=m.geom_pos[env._feet]
    poses=[];table=[];mags=[]
    for seed,title,angle,still in SCENES:
        start=len(table);bounds=[]
        for lane,k in enumerate(FAMS):
            path=folder/f'traces/{seed}_{k}.npz'
            row=mapping[seed,k]
            with np.load(path,allow_pickle=False) as z:
                q=z['qpos'];v=z['qvel'];ref=z['reference'];s=json.loads(str(z['scenario']))
                assert s==originals[seed] and str(z['policy'])==k and len(q)==row['n']+1
                sha=hashlib.sha256(q.tobytes()+v.tobytes()+z['ctrl'].tobytes()).hexdigest()
                assert sha==row['hash'] and np.isfinite(q).all() and np.isfinite(v).all()
                np.testing.assert_allclose(z['time'],np.arange(len(q))*.02,atol=1.e-8)
                h=z['angmom']
                assert h.shape==(len(q),3) and np.isfinite(h).all()
                if lane==0:reference=ref
                else:np.testing.assert_array_equal(ref,reference)
                bounds.extend([q[:,:2],ref[:,:2]])
            marks=[[int(a),int(b)-1,CUES[c]] for a,b,c in s.get('cues',[])]
            length=s['n']+26
            record=dict(seed=seed,title=title,event='G1   /   '+row['suite'].upper(),phases=marks,
                first=0,final=s['n'],repeat=1,slow=False,still=int(still),n=length,lane=lane,
                policy=k,label=['P1.10   /   PLANNER','P1.11   /   STUDENT','P1.12   /   MOMENTUM'][lane],
                reference=ref[-1].tolist(),terrain=s['terrain'],slope=float(s.get('slope',0.)),
                events=s.get('pulses',[]),segments=s['segments'],gravity=s['g'],result=row['reason'].upper(),
                passed=bool(row['precise']),fall=not row['alive'],finished=bool(row['alive']),
                source=path.name,sha256=digest(path),
                fingerprint=sha,obstacles=layout(s['terrain']),offset=len(poses),observed_until=len(q)-1)
            assert 0<=still<=s['n'] and len(q)<=s['n']+1
            moment=np.empty_like(h)
            contacts=np.empty((len(q),2,4,3))
            for j,pose in enumerate(q):
                d.qpos[:]=pose
                mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
                mj.mj_angmomMat(m,d,J,1);moment[j]=J@v[j]
                x=d.xpos[ids]+np.einsum('nij,nj->ni',d.xmat[ids].reshape(-1,3,3),offset)
                contacts[j]=d.xpos[feet]+np.einsum('abij,abj->abi',d.xmat[feet].reshape(2,4,3,3),markers)
                frame=np.concatenate((x,d.xquat[ids]),axis=1)
                poses.append(frame)
            np.testing.assert_allclose(h,moment,atol=2.e-5,rtol=1.e-6)
            bound=contacts[...,:2].reshape(-1,2)
            bounds.append(bound)
            record['moment_error']=float(np.max(np.abs(h-moment)))
            mags.extend(np.pad(np.linalg.norm(h,axis=1),(0,length-len(q)),mode='edge'))
            table.append(record)
            poses.extend([frame]*(length-len(q)))
        phi,shift,width=framing(np.vstack(bounds),angle)
        assert width<2.,(seed,width)
        for entry in table[start:]:
            entry.update(display_yaw=phi,shift=shift,max_span=width)
        print(seed,[r['result'] for r in table[start:]],'yaw',round(phi,3),'span',round(width,3),'slope',s.get('slope',0.))
    assert len(poses)==len(mags) and np.isfinite(poses).all()
    np.savez_compressed(folder/'poses.npz',links=json.dumps(links),table=json.dumps(table,ensure_ascii=False),
                        pose=np.array(poses),momentum=np.array(mags))
    print('Verified',len(table),'tracks,',len(poses),'display samples. Maximum angular momentum error',
          max(t['moment_error'] for t in table),flush=True)
if __name__=='__main__':extract(E12)
