"""Read-only reproduction of P1's nine conditions, including the pose and source checks."""
from pathlib import Path
import os
import hashlib
import sys
import json
import contextlib
import io
import numpy as np

root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0, str(root/'p1'))
import commission as c

def load(name):
    return json.loads(Path(name).read_text(encoding='utf-8'))

def verify(parent, signatures):
    for path, digest in signatures.items():
        assert hashlib.sha256((Path(parent)/path).read_bytes()).hexdigest() == digest, path

assets = load('assets/sources.json')
report = load('p1/validation.json')
verify('assets/unitree_g1', assets['sha256'])
verify('p1', report['hashes'])
print('G1 assets and motion source checksums match.')
assert c.mj.__version__ == report['mujoco']
assert report['freebase'] and c.m.nu == report['model_dof'] == 29
assert abs(c.m.body_mass.sum()-report['total_kg'])<1e-7
tests = report['tests']
assert len(tests) == 9
assert { (x['mode'], x['gravity'], x['impulse_Ns']) for x in tests } == {
    ('stand',9.81,0), ('motion',4.,0), *(('motion',9.81,n) for n in [0,2,-2,4,-4,7,-7]) }
for ref in tests:
    with contextlib.redirect_stdout(io.StringIO()):
        result = c.run(ref['mode'], ref['gravity'], ref['impulse_Ns'])
    assert result['pass'] and abs(result['measured_impulse_Ns']-ref['impulse_Ns'])<1.e-7
    for key, value in result.items():
        if key == 'mode':
            assert ref[key] == value
        else:
            np.testing.assert_allclose(value, ref[key], rtol=1.e-5, atol=1.e-7, err_msg=key)
    print('PASS', ref['mode'],ref['gravity'],'m/s^2', ref['impulse_Ns'],'N.s')
v = np.loadtxt('p1/telemetry.csv', delimiter=',', skiprows=1)
tr = np.load('p1/motion.npz',allow_pickle=False)
assert v.shape == (5001,16) and tr['body'].shape == (251,31,7)
np.testing.assert_allclose(v[::20,0],tr['t'])
np.testing.assert_allclose(tr['ctrl'],np.loadtxt('p1/commands.csv', delimiter=',',skiprows=1)[:,1:])
np.testing.assert_allclose(v[:,2].max(), tests[0]['max_tilt_deg'])
blender = load('checks/blender.json')
assert blender['frames']==len(tr['t']) and blender['transforms_checked']==30*len(tr['t'])
assert blender['max_position_error_m'] < 1e-6 and blender['max_orientation_error_rad'] < 2e-5
print('PASS 9/9 physics reruns and saved motion/Blender report consistency')
