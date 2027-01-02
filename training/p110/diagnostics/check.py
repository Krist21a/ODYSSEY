"""Run with python -B p110/diagnostics/check.py from training/. No artifacts."""
from pathlib import Path
import sys
from copy import copy
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common110 import old, run, motion
from diagnostics import assess, no_push
from diagnostics.paired import _stable, _touchdowns, UPPER_ZERO


def changed(x, **kwargs):
    r = copy(x)
    for k, v in kwargs.items():
        setattr(r, k, v)
    return r


def check():
    # Published P1.9 replay, separate from P1.10 selection and held-out tests.
    s = old(2884501)
    start = s['pulses'][0][0]
    s0 = no_push(s)
    assert s0['pulses'] == [] and s['pulses']
    r = run('p18', s)
    r0 = run('p18', s0)
    d = assess(r, r0)
    assert d['step_adjusted'] == d['recovered'] == d['resumed'] == d['step_resumed'] == 1
    assert d['same_cue_pass'] is None and d['post_cue_pass'] == 1
    assert d['step_t'] == 184 and d['step_ref_t'] == 180
    assert np.isclose(d['step_world_cm'], 3.88133477, atol=.001)
    assert np.isclose(d['recovery_s'], 1.64)
    old_fall = assess(run('p19', s), run('p19', s0))
    assert old_fall['recovery_s'] is None and old_fall['recovery_status'] == 'fall'
    assert old_fall['step_recovered'] == old_fall['resumed'] == old_fall['post_cue_pass'] == 0

    # Negative controls are software fixtures, never counted as experiment data.
    placebo = changed(r0, s=s, force=r.force)
    assert assess(placebo, r0)['step_adjusted'] == 0  # ordinary walking
    assert assess(changed(r, ctrl=r0.ctrl), r0)['step_adjusted'] == 0  # no actuator response
    assert assess(changed(r, low=np.zeros_like(r.low)), r0)['step_adjusted'] == 0  # no lift
    f = r0.ft.copy()
    f[start+2:, :, :2] += .06*r.force[start+1] / np.linalg.norm(r.force[start+1])
    u = r0.ctrl.copy()
    u[start+2:, :12] += .05
    assert assess(changed(placebo, ft=f, ctrl=u), r0)['step_adjusted'] == 0  # common translation
    assert _stable(changed(r, n=start+54), start+5).size == 0  # too short
    assert _touchdowns(changed(r, ct=np.zeros_like(r.ct)), True) == []
    frozen = r.q.copy()
    frozen[start+6:, 19:] = UPPER_ZERO
    x = assess(changed(r, q=frozen), r0)
    assert x['post_cue_pass'] == x['resumed'] == 0 and x['recovered'] == 1
    q = r0.q.copy()
    q[start, 0] += .001
    for bad in [changed(r0, q=q), changed(r0, s=dict(s0, seed=s0['seed']+1)), r]:
        try:
            assess(r, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Mismatched pair accepted')

    # A deliberately weak push during a long gesture; then a switch.
    z = motion(2884501, [(245, .20, 0.)], [(82, 2.2, 86.)], .60, 25, 100)
    z['cues'] = [[42, 170, 3], [170, 260, 4]]
    g = assess(run('p18', z), run('p18', no_push(z)))
    assert g['same_cue_pass'] == g['same_cue_resumed'] == g['resumed'] == 1, g
    stop = dict(z, pulses=[[z['b'], 2.2, 86.]])
    h = assess(run('p18', stop), run('p18', no_push(stop)))
    assert h['resumed'] is None and h['same_cue_pass'] is None
    json.dumps([d, old_fall, g, h], allow_nan=False)
    print('OK: P1.8 placement, P1.9 fall, sustained cue, stop, negative controls and pairing.')


if __name__ == '__main__':
    check()
