"""Independent, post-hoc counterfactual diagnostics for flat, one-pulse P1.10 trials.

All times are ticks at 50 Hz. A pulse (t, J, theta) acts on (t, t+5].
No measured force, future event or counterfactual is used for control.
"""
from copy import deepcopy
import numpy as np

DT = .02
UPPER_ZERO = np.array([0., 0., 0., .2, .2, 0., 1.28, 0., 0., 0.,
                       .2, -.2, 0., 1.28, 0., 0., 0.])


def no_push(spec):
    s = deepcopy(spec)
    s['pulses'] = []
    return s


def _check(r, r0):
    s = r.s
    if (s.get('terrain') != 'flat' or len(s['pulses']) != 1 or r0.s != no_push(s)
            or not np.array_equal(r.cmd, r0.cmd) or np.any(r0.force)):
        raise ValueError('A matched single-pulse flat trial and its unforced twin are required')
    t = int(s['pulses'][0][0])
    k = min(t, r.n, r0.n) + 1
    if (min(r.n, r0.n) < t and r.n != r0.n) or any(
            not np.array_equal(getattr(r, key)[:k], getattr(r0, key)[:k])
            for key in ('q', 'u', 'ctrl', 'cues')):
        raise ValueError('States, controls or cues differ before exposure')
    j = r.force[t+1:t+6].sum(axis=0)*DT
    if np.linalg.norm(j) <= 1.e-9:
        raise ValueError('An actual nonzero planned pulse is required')
    return t, j / np.linalg.norm(j)


def _touchdowns(r, strict):
    # Accepted reference landings use the P1.9 contact rule. Evidence of an
    # actual correction also requires lift, travel, and contralateral support.
    events = []
    for foot in (0, 1):
        c = r.ct[:, foot]
        changes = np.flatnonzero(c[1:] != c[:-1]) + 1
        for lo, td in zip(changes[:-1], changes[1:]):
            if not c[td] or td-lo < 3 or td >= r.n or not c[td+1]:
                continue
            if strict and (td-lo < 4 or td+2 > r.n or not c[td+2]
                    or r.low[lo:td, foot].max() < .005
                    or np.linalg.norm(r.ft[td, foot, :2]-r.ft[lo-1, foot, :2]) < .030
                    or r.ct[lo:td, 1-foot].mean() < .60):
                continue
            events.append((int(td), foot, int(lo)))
    return sorted(events)


def _placement(r, r0, t, direction, events):
    # Ensure the control could have observed the perturbation before landing.
    pair_ok = r0.n >= t+76
    out = dict(step_pair_valid=int(pair_ok), step_adjusted=0 if pair_ok else None,
               step_t=None, step_foot=None, step_kind=None, step_ref_t=None,
               step_delay_s=None, step_air_s=None, step_lift_mm=None,
               step_world_cm=None, step_relative_cm=None, step_control_deg=None)
    if not pair_ok:
        return out
    nominal = _touchdowns(r0, False)
    used = set()
    for td, foot, lo in events:
        if not t < td <= t+60:
            continue
        options = [b for b, side, _ in nominal if side == foot and b > t
                   and abs(b-td) <= 15 and (b,side) not in used]
        if options:
            anchor = min(options, key=lambda b: abs(b-td))
            used.add((anchor,foot))
            kind = 'redirected'
        elif r0.ct[max(t, td-15):td+16, foot].all():
            anchor = td
            kind = 'extra'
        else:
            continue
        if td < t+5:
            continue
        ix = (slice(t+2, td), slice(6*foot, 6*foot+6))
        leg = np.sqrt(np.mean((r.ctrl[ix]-r0.ctrl[ix])**2, axis=1))
        changed = leg >= .010
        if not np.any(changed[1:] & changed[:-1]):
            continue
        delta = (r.ft[td, :, :2]-r0.ft[anchor, :, :2]) @ direction
        world = delta[foot]
        relative = world-delta[1-foot]
        if world < .020 or relative < .015:
            continue
        out.update(step_adjusted=1, step_t=td, step_foot=('left','right')[foot],
                   step_kind=kind, step_ref_t=anchor, step_delay_s=(td-t)*DT,
                   step_air_s=(td-lo)*DT, step_lift_mm=float(1000*r.low[lo:td,foot].max()),
                   step_world_cm=float(100*world), step_relative_cm=float(100*relative),
                   step_control_deg=float(np.rad2deg(leg.max())))
        break
    return out


def _stable(r, end):
    # Average CoM speed over 800 ms instead of phase-locking to a gait clock.
    # Confirm only after 200 ms of uninterrupted passing samples.
    b = np.arange(end+40, r.n+1)
    v = (r.com[b, :2]-r.com[b-40, :2])/.8
    goal = (r.ref[b, :2]-r.ref[b-40, :2])/.8
    speed = np.linalg.norm(goal, axis=1)
    moving = speed >= .10
    ok = ((np.linalg.norm(v-goal, axis=1) <= np.where(moving, .135, .08))
          & (~moving | ((v*goal).sum(axis=1) >= .50*speed**2))
          & (r.t[b,4] <= np.deg2rad(12)) & (r.t[b,8] <= 2.)
          & (np.abs(r.t[b,3]-r.ref[b,2]) <= .25)
          & (r.com[b,2] >= .56) & r.ct[b].any(axis=1))
    if len(ok) < 11:
        return np.empty(0, int)
    return b[10:][np.convolve(ok.astype(int), np.ones(11, int), 'valid') == 11]


def _gesture(r, ix):
    # The original independent 17-joint demonstration, not the controller target.
    if r.fall or ix[-1] > r.n:
        return 0, None, None
    actual = r.q[ix, 19:] - UPPER_ZERO
    target = r.human[ix]
    err = float(np.rad2deg(np.sqrt(np.mean((actual-target)**2))))
    target = target-target.mean(axis=0)
    gain = None
    if np.mean(target**2) >= np.deg2rad(2.)**2:
        # A constant pose or a very attenuated motion cannot match a moving cue.
        gain = float(np.sum((actual-actual.mean(axis=0))*target)/np.sum(target**2))
    return int(err <= 5. and (gain is None or gain >= .4)), err, gain


def _continue(r, t, events, confirmations):
    # Fixed windows, eligibility from the planned commands even if the robot fell.
    a, b = t+5+50, t+5+130
    cues = np.zeros(r.s['n']+1, int)
    for i, j, c in r.s.get('cues', []):
        cues[i:j] = c
    if not np.array_equal(cues[:r.n+1], r.cues):
        raise ValueError('Gesture schedule does not match rollout')
    post = np.arange(a, min(b, len(cues)))
    active = post[cues[post] > 0]
    has_cue = (b <= r.s['n'] and len(active) >= 20 and
               np.any(active[19:]-active[:-19] == 19))
    same = t >= 15 and a+20 <= r.s['n'] and cues[t] > 0 and (cues[t-15:a+20] == cues[t]).all()
    ok, pose, gain = _gesture(r, active) if has_cue else (None, None, None)
    hold, err, _ = _gesture(r, np.arange(a, a+20)) if same else (None, None, None)
    walking = b <= r.s['n'] and np.all(r.cmd[a:b, 0] >= .10)
    out = dict(post_pose_deg=pose, post_motion_gain=gain, post_cue_pass=ok,
               same_cue_pass=hold, same_cue_deg=err, same_cue_resumed=None,
               post_progress=None, post_com_error_mps=None, post_heading_deg=None,
               post_two_feet=None, resumed=0 if walking else None)
    if not walking:
        return out
    if not r.fall and r.n >= b:
        ref = np.diff(r.ref[a:b+1, :2], axis=0)
        unit = ref/np.linalg.norm(ref, axis=1)[:,None]
        dx = np.diff(r.com[a:b+1, :2], axis=0)
        ratio = float(np.sum(dx*unit)/np.linalg.norm(ref, axis=1).sum())
        drift = float(np.linalg.norm(np.sum(dx-ref, axis=0))/1.6)
        yaw = float(abs(r.t[b, 3]-r.ref[b, 2]))
        both = len({f for td, f, lo in events if a <= td < b}) == 2
        resumed = (np.any(confirmations <= b) and both and ratio >= .55 and
                   drift <= .135 and yaw <= .20 and ok != 0)
        out.update(post_progress=ratio, post_com_error_mps=drift,
                   post_heading_deg=float(np.rad2deg(yaw)), post_two_feet=int(both),
                   resumed=int(resumed))
    if same:
        out['same_cue_resumed'] = int(out['resumed'] and hold)
    return out


def assess(r, r0):
    """Return plain JSON values for one forced rollout and its same-policy twin."""
    t, direction = _check(r, r0)
    end = t+5
    events = _touchdowns(r, True)
    result = _placement(r, r0, t, direction, events)
    stable = _stable(r, end)
    success = bool(not r.fall and len(stable))
    td = result['step_t']
    step_ok = bool(success and td is not None and np.any(stable >= td+10))
    status = ('pre_push_fall' if r.n <= t else 'fall' if r.fall else 'confirmed' if success
              else 'short_horizon' if r.n < end+50 else 'unconfirmed')
    result.update(push_complete=int(r.n >= end), recovered=int(success),
                  recovery_status=status, recovery_observed_s=max(0, r.n-end)*DT,
                  recovery_s=(int(stable[0])-end)*DT if success else None,
                  step_recovered=int(step_ok) if result['step_pair_valid'] else None)
    result.update(_continue(r, t, events, stable))
    resumed = result['resumed']
    result['step_resumed'] = (int(step_ok and resumed and
                                  np.any((stable >= td+10) & (stable <= end+130)))
                              if result['step_pair_valid'] and resumed is not None else None)
    return result
