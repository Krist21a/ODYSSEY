"""Bind original simulation, camera, editable sets, sound and encoded movie. No frame caches needed."""
from pathlib import Path
import json,hashlib,sys,subprocess
import numpy as np
B=Path(__file__).resolve().parents[1]
def get(rel):return json.loads((B/rel).read_text('utf8'))
def h(rel):
    with (B/rel).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    p=get('source/manifest.json');v=get('source/physical_check.json')
    assert p['npz_sha256']==v['takes_sha256']==h('source/takes.npz')
    assert p['xml_sha256']==h('../../ASTERIA/assets/unitree_g1/g1.xml')
    for field,ref in [('p113_lock','run/lock.json'),('p113_gains','run/frozen.npz'),('reference','run/reference.npz'),('transfer_choice','weight13/choice.json')]:
        assert p[field+'_sha256']==h('../p113/'+ref)
    with np.load(B/'source/takes.npz') as a,np.load(B/'shot/independent.npz') as b:
        for k in ('qpos','qvel','ctrl','contact','load','feet','body','com','push','links'):
            np.testing.assert_array_equal(a[k],b[k])
        for c,t in zip(p['cuts'],v['checks'],strict=True):
            assert h('../'+c['trace'])==c['file_sha256'] and c['motion_sha256']==t['fingerprint']
            f=slice(c['first'],c['last']+1)
            np.testing.assert_array_equal(a['tick'][f],np.arange(c['first_tick'],c['last_tick']+1,2))
            with np.load(B.parent/c['trace']) as raw:
                for k in ('qpos','qvel','ctrl','contact','load','feet','com','push','time'):
                    np.testing.assert_array_equal(a[k][f],raw[k][a['tick'][f]])
    camera=h('shot/camera.json')
    for name in ['shot/playback_check','source/raw_check','source/reprojection','stage/rig_registration','stage/rig_baked','stage/rig_surface','stage/rig_clearance']:
        assert get(name+'.json')['camera_sha256']==camera,name
    raw=get('source/raw_check.json')
    assert raw['source_sha256']==p['npz_sha256'] and raw['frames']==list(range(300,430))
    assert raw['max_gl_reprojection_error_px']<.001
    direct=get('source/reprojection.json')
    assert direct['max_error_px']<.01
    for r in direct['samples']:
        assert r['blender_project_sha256']==h("shot/preview/%04d.json"%r['frame'])
    surf=get('stage/rig_surface.json')
    baked=get('stage/rig_baked.json')['sets']
    for s in get('shot/playback_check.json')['scenes']:
        n=s['set'];sha=h(f'shot/LastShift_{n}.blend')
        assert sha==s['sha256'] and not s['unpacked_image_paths']
        if n=='Station':continue
        assert sha==baked[n]['sha256']==surf[n]['baked_sha256']
        assert baked[n]['max_pivot_pixel_error']<.01 and s['max_nominal_projection_error_px']<.01
        for k in surf[n]['shots']:
            for o in k['overlaps']:
                assert not o['line_of_sight_at_0_5_mm'],(k['first'],o)
    deck=get('stage/rig_deck.json')
    assert sum(t['centers']+t['pads'] for t in deck.values())==5750
    assert not any(t['outside_centers'] or t['outside_pads'] for t in deck.values())
    events=get('post/events.json')
    assert len(events['landings'])==len(get('source/steps.json'))==43
    print('Motion, 575 poses, projections, geometry, cameras and 43 landings agree.',flush=True)
    for f in ['post/sound114.py','post/cut114.py']:
        subprocess.run([sys.executable,'-B',str(B/f),'--check'],check=True)
    m=get('post/master.json')
    assert m['frames']==700 and m['sha256']==h('post/ASTERIA_LastShift.mp4')
    assert m['wipe_x']['300']==m['wipe_x']['429']==1920
    assert all(m['wipe_x'][str(i)]==0 for i in range(319,411))
    print('Release verified',m['sha256'])
if __name__=='__main__':run()
