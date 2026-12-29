"""Offline free-base G1 contract tests. Run with 26_ECHO/.sim Python."""
import json
import time
import unittest

import numpy as np
import mujoco as mj

from g1_env import G1Env


class TestStanding(unittest.TestCase):
    def test_layout_limits_and_invalid_actions(self):
        e = G1Env()
        o = e.reset(313)
        self.assertEqual(e.model.opt.timestep, .002)
        self.assertEqual(e.substeps, 10)
        self.assertEqual(e.dt, .02)
        self.assertEqual(e.act_dim, 29)
        self.assertEqual(e.obs_dim, 93)
        self.assertEqual(o.dtype, np.float32)
        self.assertEqual(o.shape, (93,))
        self.assertTrue(np.isfinite(o).all())
        self.assertEqual(e.model.jnt_type[0], mj.mjtJoint.mjJNT_FREE)
        np.testing.assert_allclose(o[61:64], -e.data.xmat[1, 6:], atol=2e-7)
        for bad in (np.zeros(3), np.full(29, np.inf), np.full(29, np.nan)):
            with self.assertRaises(ValueError):
                e.step(bad)
        act = np.linspace(-2, 2, 29)
        obs, _, _, _, _ = e.step(act)
        self.assertAlmostEqual(e.data.time, e.dt)
        np.testing.assert_allclose(obs[64:], np.clip(act, -1, 1), atol=1e-7)
        self.assertLessEqual(abs(e.data.ctrl - e.stand).max(), .0700001)
        np.testing.assert_allclose(obs[61:64], -e.data.xmat[1, 6:], atol=2e-7)

    def test_termination_and_truncation(self):
        e = G1Env(horizon=30)
        zero = np.zeros(29)
        e.reset(7, push=False)
        for i in range(30):
            _, _, dead, limit, info = e.step(zero)
            self.assertEqual(limit, bool(i == 29))
            self.assertFalse(dead)
        self.assertEqual(info["reason"], "timeout")
        np.testing.assert_array_equal(e.data.ctrl, e.stand)
        with self.assertRaises(RuntimeError):
            e.step(zero)
        e.reset(3, push=False)
        e.data.qpos[3:7] = [np.cos(.51), np.sin(.51), 0, 0]
        _, _, dead, limit, info = e.step(zero)
        self.assertTrue(dead)
        self.assertFalse(limit)
        self.assertEqual(info["reason"], "fall")

    def test_pairs_force_and_reproducibility(self):
        a, b = G1Env(), G1Env()
        zero = np.zeros(29)
        for push in [False, True]:
            np.testing.assert_array_equal(a.reset(179), b.reset(179, push=push))
            self.assertTrue(json.dumps(a.scenario))
            start = a.scenario["push_start"]
            for _ in range(start):
                np.testing.assert_array_equal(a.step(zero)[0], b.step(zero)[0])
            impulses = []
            for j in range(7):
                oa, _, _, _, info = a.step(zero)
                ob, _, _, _, _ = b.step(zero)
                self.assertEqual(info["pushed"], j < 5)
                if push:
                    np.testing.assert_array_equal(oa, ob)
                else:
                    self.assertFalse(np.array_equal(oa, ob))
                impulses.append(a.data.xfrc_applied.copy()*a.dt)
            self.assertAlmostEqual(np.linalg.norm(np.sum(impulses, axis=0)),
                                   a.scenario["push_impulse"], places=10)

    def test_snapshot(self):
        a, b = G1Env(4), G1Env(4)
        self.assertEqual(a.model.opt.gravity[2], -4.)
        a.reset(596)
        for _ in range(a.scenario["push_start"] + 2):
            o, *_ = a.step(np.zeros(29))
        saved = a.state_dict()
        np.testing.assert_array_equal(o, b.load_state_dict(saved))
        rng = np.random.default_rng(3)
        for _ in range(40):
            action = rng.normal(0, .05, size=29)
            x, y = a.step(action), b.step(action)
            np.testing.assert_array_equal(x[0], y[0])
            np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
            np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
            self.assertEqual(x[1:], y[1:])
            self.assertGreaterEqual(x[-1]["slip"], 0.)
            self.assertTrue(np.isfinite(x[1]))
            if x[2] or x[3]:
                break


def calibration(n):
    e = G1Env()
    zero = np.zeros(e.act_dim)
    for g in [9.81, 4.]:
        if g == 4:
            e = G1Env(g)
        for push in (False, True):
            count = n if push else 4
            fall = 0
            steps = 0
            t0 = time.perf_counter()
            for i in range(count):
                e.reset(4100120+i, push=push)
                for _ in range(e.horizon):
                    _, _, dead, limit, _ = e.step(zero)
                    steps += 1
                    if dead or limit:
                        fall += int(dead)
                        break
            print(f"gravity={g} push={push} zero-offset falls={fall}/{count} "
                  f"throughput={steps/(time.perf_counter()-t0):.0f} ctrl steps/s", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--calibrate":
        calibration(int(sys.argv[2]))
    else:
        unittest.main(verbosity=2)
