r"""Short deterministic development checks. Run from training with
..\..\26_ECHO\.sim\Scripts\python.exe -B p16\test_gait.py
No optimizer, GPU or external perturbations are used.
"""
import unittest

import numpy as np

if __package__:
    from . import engine, gait
else:
    import engine
    import gait


SEEDS = (320013, 320027, 320042)
CASES = ((.16, 0.), (.225, 0.), (.185, .34), (.185, -.34), (0., .38), (0., -.38))
N, START, STOP = 226, 22, 40


def measure(v, w, seed):
    case = engine.walk(seed, v, w, n=N, start=START, stop=STOP)
    track, _, _, low, landings, _, fall, _ = engine.trial(gait.__name__, None, case)
    # Integrate displacement in the instantaneous body frame, including the
    # slowdown after the command ends. This differs from world x along a turn.
    dx, dy = np.diff(track[:, :2], axis=0).T
    yaw = track[:-1, 3]
    forward = (dx*np.cos(yaw) + dy*np.sin(yaw)).sum()
    lateral = (dy*np.cos(yaw) - dx*np.sin(yaw)).sum()
    return np.array([
        len(track)-1, float(fall), forward, lateral, track[-1, 3]-track[0, 3],
        track[:, 4].max(), track[:, 9].sum(), len(landings), low.max(),
        track[-6:, 12].mean(),
    ])


class GaitChecks(unittest.TestCase):
    def test_idle_and_parameters(self):
        self.assertEqual(gait.DEFAULT.shape, (len(gait.PARAMETERS),))
        self.assertEqual(gait.DEFAULT.shape, gait.SIGMA.shape)
        self.assertTrue(np.all(gait.SIGMA > 0))
        ctl = gait.Controller()
        env = engine.environment(N, 9.81)
        env.reset(SEEDS[0], push=False)
        np.testing.assert_array_equal(ctl.act(env), np.zeros(29))
        np.testing.assert_array_equal(ctl.act(env, .16), gait.Controller(gait.DEFAULT).act(env, .16))
        with self.assertRaises(ValueError):
            gait.Controller(gait.DEFAULT[:-1])

    def test_flat_ground(self):
        duration = (N-START-STOP) * engine.G1Env.dt
        print("Mean over development seeds", SEEDS)
        print("v w | body_dx_m body_dy_m yaw_rad peak_tilt_rad slip_m landings max_clear_m end_speed_mps")
        for v, w in CASES:
            rows = []
            for seed in SEEDS:
                with self.subTest(seed=seed, v=v, w=w):
                    row = measure(v, w, seed)
                    rows.append(row)
                    n, fall, fwd, side, angle, tilt, slip, count, high, end = row
                    self.assertTrue(np.isfinite(row).all())
                    self.assertEqual(n, N)
                    self.assertFalse(fall)
                    self.assertLess(abs(fwd - v*duration), .10)
                    self.assertLess(abs(side), .085)
                    self.assertLess(abs(angle - w*duration), .18)
                    self.assertLess(tilt, .16)
                    self.assertLess(slip, .20)
                    self.assertLess(end, .15)
                    if v > 0:
                        self.assertGreaterEqual(count, 3)
                        self.assertGreater(high, .01)
            if rows:
                print(v, w, "|", *np.round(np.mean(rows, axis=0)[2:], 4))


if __name__ == "__main__":
    unittest.main()
