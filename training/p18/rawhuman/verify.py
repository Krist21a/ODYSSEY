"""Check stored geometry and characterize stance and bilateral step timing. No fitting."""
from extract import *
def audit():
    source=json.loads((ROOT/'records.json').read_text(encoding='utf8'))
    checks={}
    expected=set(rec['id'] for rec in source['sources'])
    assert set(f.stem for f in ROOT.glob('*.bvh'))==expected
    for rec in source['sources']:
        key=rec['id']
        bvh=ROOT/(key+'.bvh')
        assert sha256(bvh.read_bytes()).hexdigest()==rec['raw_sha256']
        data,rep=read_clip(bvh)
        with np.load(ROOT/(key+'.npz'),allow_pickle=False) as saved:
            assert set(saved.files)==set(data)
            for field,arr in data.items():
                assert np.array_equal(saved[field],arr),field
        local=data['local']; world=data['world']; R=data['world_R']
        assert np.isfinite(local).all() and np.isfinite(world).all()
        assert np.max(np.abs(np.linalg.det(R)-1))<1.e-10
        assert np.max(np.abs(R@R.swapaxes(-1,-2)-np.eye(3)))<1.e-10
        assert np.min(local[:,11,1]-local[:,14,1])>.06
        assert np.max(np.abs(local[:,0]))<1.e-10
        assert data['source_frame'][0]==1 and len(data['source_frame'])==rec['count']
        np.testing.assert_allclose(np.diff(data['time']),1/FPS,atol=1.e-12)
        # These conversion calibration arms slope down by 8 degrees on both sides.
        arm=data['tpose'][[13,16]]-data['tpose'][[11,14]]
        np.testing.assert_allclose(np.rad2deg(np.arctan2(arm[:,2],np.abs(arm[:,1]))),-8.,atol=.03)
        for a,b in [(1,2),(2,3),(3,4),(5,6),(6,7),(7,8),(11,12),(12,13),(14,15),(15,16)]:
            assert np.ptp(np.linalg.norm(local[:,a]-local[:,b],axis=1))<1.e-10
        checks[key]=dict(frames=len(local),reconstructed=True,proper_rotations=True,constant_bone_lengths=True)
        if key in ('07_04','07_05','08_04'):
            marks=data['extrema']
            assert (np.diff(marks[:,1])!=0).all() and len(marks)>=5
            # Use left-to-left extrema intervals. The last partial stride is not extrapolated.
            left=marks[marks[:,1]==1,0]
            assert len(left)==3
            forward=np.einsum('ij,ij->i',np.gradient(world[:,0],1/FPS,axis=0),R[:,0,:,0])
            assert np.median(forward)>.65
            knee=[]
            for a,b,c in ((1,2,3),(5,6,7)):
                f=local[:,b]-local[:,a]
                g=local[:,c]-local[:,b]
                cos=np.sum(f*g,axis=1)/(np.linalg.norm(f,axis=1)*np.linalg.norm(g,axis=1))
                knee.append(np.rad2deg(np.arccos(np.clip(cos,-1,1))))
            checks[key].update(full_cycles=[[int(i),int(j)] for i,j in zip(left,left[1:])],
                 knee_flexion_p05_p95_deg=np.percentile(np.stack(knee),[5,95]).tolist(),
                 stride_time_s=(np.diff(left)/FPS).tolist(),
                 signed_forward_speed_mps_median=float(np.median(forward)))
    for key,lo,hi in [('82_08',60,900),('113_21',60,1250),('16_33',237,285)]:
        d=np.load(ROOT/(key+'.npz'))
        root=d['root'][lo:hi]
        checks[key]['stance']=dict(start_inclusive=lo,end_exclusive=hi,pelvis_range_m=np.ptp(root,axis=0).tolist(),
            median_joint_local_m=np.median(d['local'][lo:hi],axis=0).tolist())
    assert max(checks['82_08']['stance']['pelvis_range_m'][:2])<.11
    result=dict(clips=len(checks),capture_frames=sum(r['count'] for r in source['sources']),
                seconds=sum(r['seconds'] for r in source['sources']),bvh_bytes=sum(r['bytes'] for r in source['sources']),
                tests=checks,source_docs={name:dict(source=SOURCE+name,sha256=sha256((ROOT/name).read_bytes()).hexdigest())
                    for name in ('cmu-mocap-index-text.txt','READMEFIRST.txt')})
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print({k:v for k,v in result.items() if k not in ('tests','source_docs')})
    for key,d in checks.items():
        if 'full_cycles' in d:print(key,d)
        if 'stance' in d:print(key,d['stance']['pelvis_range_m'])
if __name__=='__main__':audit()
