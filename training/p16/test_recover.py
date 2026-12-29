"""Short engineering tests. The disturbance is set by the test harness only."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1_env import G1Env
if __package__:
    from . import recover
else:
    import recover

def trial(env, push, angle=180, seed=310135, params=None, debug=False):
    if not 310000 <= seed <= 319999:
        raise ValueError("Engineering cases must use a development seed")
    c = recover.Controller(params)
    env.reset(seed, push=False)
    phi = math.radians(angle)
    onset = 45
    duration = 5
    force = push/(duration*env.dt)
    env.scenario.update(push=bool(push), push_start=onset, push_steps=duration,
                        push_angle=phi, push_impulse=push,
                        force_xy=[math.cos(phi)*force, math.sin(phi)*force])
    env._make_schedule()
    feet = env.data.geom_xpos[env._feet].mean(1)
    lifts = np.zeros(2)
    air = np.zeros(2)
    streak = np.zeros(2, dtype=int)
    lift_at_step = np.zeros(2)
    takeoff = feet[:, :2].copy()
    landed_steps = np.zeros(2, dtype=int)
    ok = 0
    tilt_max = 0.
    for i in range(env.horizon):
        a = c.act(env)
        _, _, done, end, info = env.step(a/env.max_offset)
        d = env.data
        f = d.geom_xpos[env._feet]
        h = (f[:,:,2] - env.model.geom_size[env._feet, 0]).min(1)
        walk = f.mean(1)-feet
        contact = env._touch.any(axis=1)
        if i>=onset:
            lifts=np.maximum(lifts,h)
            air += ~contact
            for leg in (0, 1):
                if not contact[leg]:
                    streak[leg] += 1
                    lift_at_step[leg] = max(lift_at_step[leg], h[leg])
                else:
                    if (streak[leg] >= 3 and lift_at_step[leg] > .01
                            and np.linalg.norm(f[leg, :, :2].mean(0) - takeoff[leg]) > .03):
                        landed_steps[leg] += 1
                    streak[leg] = 0
                    lift_at_step[leg] = 0.
                    takeoff[leg] = f[leg, :, :2].mean(0)

            tilt_max=max(tilt_max,info["tilt"])
        if i>=onset+duration and info['tilt']<math.radians(5) and np.linalg.norm(d.qvel[3:6])<.5 and contact.all():
            ok += 1
        else:
            ok = 0
        if debug and (onset-1<=i<onset+34 or i%10==0):
            def cm(z):return np.round(np.array(z)*100).astype(int)
            print(i,c.elapsed, *cm(c.capture), '|',*cm(d.subtree_com[1,:2]),'|', *cm(walk[:,:2].ravel()), '|', *cm(h), '|', *cm(d.qpos[4:7]*2),'|', *cm(d.qpos[7:9]))
        if done or end:
            break
    status = "N" if done else ("Y" if ok >= 10 else "?")
    return (status, i+1, c.elapsed, np.round(lifts*1000,1).tolist(),
            np.round(walk[:,:2].ravel()*100).astype(int).tolist(), air.astype(int).tolist(),
            round(math.degrees(tilt_max),1), landed_steps.tolist())


class TestRecovery(unittest.TestCase):
    def test_no_future_disturbance_input(self):
        env = G1Env()
        env.max_offset = 1.5
        prefix = []
        for push in (True, False):
            controller = recover.Controller()
            env.reset(310135, push=push)
            cmds = []
            for _ in range(31):
                command = controller.act(env)
                self.assertEqual(command.shape, (29,))
                self.assertTrue(np.isfinite(command).all())
                self.assertLessEqual(np.abs(command).max(), env.max_offset)
                cmds.append(command)
                env.step(command/env.max_offset)
            prefix.append(cmds)
        np.testing.assert_array_equal(*prefix)

    def test_stationary_and_recovery_steps(self):
        env = G1Env()
        env.max_offset = 1.5
        standing = trial(env, 0.)
        self.assertEqual((standing[0], standing[2], standing[-1]), ("Y", -1, [0, 0]))
        for angle, impulse in [(180, 11), (180, 14), (0, 11), (90, 14), (270, 14), (135, 14)]:
            with self.subTest(angle=angle, impulse=impulse):
                case = trial(env, impulse, angle)
                self.assertEqual(case[0], "Y", case)
                self.assertGreaterEqual(sum(case[-1]), 1, case)


if __name__=="__main__":
    e=G1Env()
    e.max_offset=1.5
    if len(sys.argv)>1:
        print(trial(e,float(sys.argv[1]),float(sys.argv[2]),debug=True))
    else:
        print("deg  N.s  (settled, frames, after trigger, lifts mm, net xy cm, air frames, tilt deg, steps)")
        for ang in [180,0,90,270,135,45]:
            for force in ([0,5,8,11,14] if ang==180 else [11,14]):
                print(ang,force,trial(e,force,ang))
