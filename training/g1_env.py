"""Headless standing and disturbance recovery on the original free-base Unitree G1.

The model is compiled in memory, so no asset is overwritten. Only a flat floor
and the requested uniform gravity are added. Observations do not expose the
world pose, force schedule or contact list. Time units are seconds.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
from functools import lru_cache
import math
import copy

import mujoco as mj
import numpy as np

ASSET = Path(__file__).resolve().parents[1] / "ASTERIA" / "assets" / "unitree_g1"
STATE = mj.mjtState.mjSTATE_INTEGRATION


@lru_cache(maxsize=1)
def _template():
    root = ET.parse(ASSET / "g1.xml").getroot()
    meshdir = ASSET / root.find("compiler").get("meshdir")
    files = {m.get("file"): (meshdir / m.get("file")).read_bytes()
             for m in root.findall("asset/mesh")}
    root.find("compiler").set("meshdir", "")
    ET.SubElement(root.find("worldbody"), "geom", name="floor", type="plane",
                  size="0 0 .1", rgba=".22 .26 .31 1")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)
    if ((m.nq, m.nv, m.nu) != (36, 35, 29) or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
            or m.opt.timestep != .002
            or not np.array_equal(m.actuator_trnid[:, 0], np.arange(1, 30))):
        raise RuntimeError("Unexpected G1 dynamics or actuator layout")
    return m


class G1Env:
    obs_dim, act_dim = 93, 29
    substeps, dt = 10, .020
    max_offset = .070  # radians

    def __init__(self, gravity=9.81, horizon=200):
        self.gravity, self.horizon = float(gravity), int(horizon)
        if self.horizon < 1 or not 0 < self.gravity < 100:
            raise ValueError("Expected positive horizon and gravity")
        m = self.model = copy.copy(_template())
        m.opt.gravity[:] = (0, 0, -self.gravity)
        self.data = mj.MjData(m)
        self.key = m.key("stand").id
        self.stand = m.key_ctrl[self.key].copy()
        self._lo, self._hi = m.actuator_ctrlrange.T
        self._torso = m.body("torso_link").id
        self._floor = m.geom("floor").id
        self._feet = np.array([np.flatnonzero((m.geom_bodyid == m.body(side+"_ankle_roll_link").id)
                                  & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
                              for side in ("left", "right")])
        assert self._feet.shape == (2, 4)
        self._last = np.zeros(self.act_dim)
        self._schedule = np.zeros((self.horizon, 2))
        self.scenario = {}
        self._done = True

    def _obs(self):
        d = self.data
        # Root angular velocity is local for a free joint. The projected
        # gravity estimate is ideal, obtained analytically from orientation.
        o = np.empty(93, np.float32)
        o[:29] = d.qpos[7:] - self.stand
        o[29:58] = d.qvel[6:]
        o[58:61] = d.qvel[3:6]
        w, x, y, z = d.qpos[3:7]
        o[61:64] = 2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1
        o[64:] = self._last
        return o

    def _feet_state(self):
        d = self.data
        # One row per foot. Track only sphere centres with floor contact.
        xyz = d.geom_xpos[self._feet, :2]
        pairs = d.contact.geom
        touched = np.zeros(self.model.ngeom, dtype=bool)
        touched[pairs[pairs[:, 0] == self._floor, 1]] = True
        touched[pairs[pairs[:, 1] == self._floor, 0]] = True
        return xyz, touched[self._feet]

    def _make_schedule(self):
        s = self.scenario
        self._schedule.fill(0)
        a = s["push_start"]
        self._schedule[a:a+s["push_steps"]] = s["force_xy"]

    def reset(self, seed, push=True):
        rng = np.random.default_rng(int(seed))
        m, d = self.model, self.data
        mj.mj_resetDataKeyframe(m, d, self.key)
        # Matched push/no-push episodes start with the same small pose jitter.
        rotvec = rng.uniform(-.008, .008, 3)
        mj.mju_quatIntegrate(d.qpos[3:7], rotvec, 1.)
        d.qpos[7:] += rng.uniform(-.004, .004, self.act_dim)
        d.qvel[3:6] = rng.uniform(-.018, .018, 3)
        mj.mj_fwdPosition(m, d)
        # Remove any initial penetration without constraining subsequent motion.
        d.qpos[2] += .00004 - np.min(d.geom_xpos[self._feet, 2] - m.geom_size[self._feet, 0])
        self._last.fill(0)
        self._step, self._done = 0, False
        start = min(int(rng.integers(31, 69)), max(0, self.horizon - 6))
        steps = min(self.horizon, 5)
        angle = float(rng.uniform(-math.pi, math.pi))
        impulse = float(rng.uniform(4., 15.)) if push else 0.
        force = impulse / (steps * self.dt)
        self.scenario = dict(seed=int(seed), push=bool(push), gravity=self.gravity,
                             push_start=start, push_steps=steps, push_angle=angle,
                             push_impulse=impulse, force_xy=[force*math.cos(angle), force*math.sin(angle)])
        self._make_schedule()
        mj.mj_forward(m, d)
        self._xy, self._touch = self._feet_state()
        return self._obs()

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset(seed) before stepping a new episode.")
        a = np.asarray(action, dtype=np.float64)
        if a.shape != (self.act_dim,) or not np.isfinite(a).all():
            raise ValueError("Expected a finite vector of 29 offsets")
        a = np.clip(a, -1., 1.)
        m, d = self.model, self.data
        change = a - self._last
        self._last[:] = a
        d.ctrl[:] = np.clip(self.stand + self.max_offset*a, self._lo, self._hi)
        f = self._schedule[self._step]
        d.xfrc_applied[self._torso, :2] = f
        mj.mj_step(m, d, nstep=self.substeps)
        self._step += 1
        # Make contact and kinematics correspond to qpos at t, not t-2 ms.
        mj.mj_fwdPosition(m, d)
        obs = self._obs()
        if not np.isfinite(obs).all() or d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError("Invalid MuJoCo integration")
        xy, touch = self._feet_state()
        active = touch & self._touch
        displacement = np.linalg.norm(xy - self._xy, axis=2)
        slip = float(.5 * ((displacement * active).sum(axis=1)
                            / np.maximum(active.sum(axis=1), 1)).sum())
        self._xy, self._touch = xy, touch
        tilt = math.acos(max(-1., min(1., -float(obs[63]))))
        fallen = bool(d.qpos[2] < .58 or tilt > .78)
        timeout = bool(self._step >= self.horizon and not fallen)
        self._done = fallen or timeout
        omega = d.qvel[3:6]
        qerr = d.qpos[7:] - self.stand
        reward = (.35 + .42*math.exp(-75*tilt*tilt)
                  + .15*math.exp(-.75*float(omega @ omega))
                  + .08*math.exp(-3*float(qerr @ qerr))
                  - .06*float(a @ a)/29 - .045*float(change @ change)/29
                  - min(.2, 24*slip) - 5.*fallen)
        return obs, reward, fallen, timeout, {
            "tilt": tilt, "slip": slip, "pushed": bool(f[0] or f[1]),
            "reason": "fall" if fallen else "timeout" if timeout else "running",
        }

    def state_dict(self):
        if not self.scenario:
            raise RuntimeError("No episode yet")
        state = np.empty(mj.mj_stateSize(self.model, STATE))
        mj.mj_getState(self.model, self.data, state, STATE)
        return dict(state=state, scenario=copy.deepcopy(self.scenario), step=self._step,
                    done=self._done, horizon=self.horizon, last=self._last.copy(),
                    xy=self._xy.copy(), touch=self._touch.copy())

    def load_state_dict(self, snapshot):
        if snapshot["horizon"] != self.horizon or snapshot["scenario"]["gravity"] != self.gravity:
            raise ValueError("Checkpoint environment differs from configuration")
        self.scenario = copy.deepcopy(snapshot["scenario"])
        self._step, self._done = snapshot["step"], snapshot["done"]
        self._last[:] = snapshot["last"]
        self._xy, self._touch = snapshot["xy"].copy(), snapshot["touch"].copy()
        self._make_schedule()
        mj.mj_resetData(self.model, self.data)
        mj.mj_setState(self.model, self.data, snapshot["state"], STATE)
        mj.mj_forward(self.model, self.data)
        mj.mj_setState(self.model, self.data, snapshot["state"], STATE)
        return self._obs()
