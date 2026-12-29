"""Replay the exported joint poses offline using the original MuJoCo geometry."""
from pathlib import Path
import time
import os
import sys
import numpy as np
import mujoco as mj

root = Path(__file__).resolve().parents[1]
os.chdir(root)  # Relative path also works in non-ASCII Windows workspaces.
model = mj.MjModel.from_xml_path('assets/unitree_g1/scene.xml')
data = mj.MjData(model)
recording = np.load(root / 'p1/motion.npz', allow_pickle=False)

def seek(index):
    data.qpos[:] = recording['qpos'][index]
    data.ctrl[:] = recording['ctrl'][index]
    data.time = float(recording['t'][index])
    mj.mj_forward(model, data)

def check():
    err = 0.0
    for i, expected in enumerate(recording['body']):
        seek(i)
        err = max(err, float(np.abs(data.xpos-expected[:, :3]).max()))
        # q and -q describe the same orientation.
        assert np.max(np.abs(np.abs((data.xquat*expected[:,3:]).sum(axis=1))-1)) < 1e-8
    assert err < 1e-7
    print('Verified', len(recording['t']), 'forward kinematics samples. Max component error (m)', err)

if __name__ == '__main__':
    check()
    if '--check' not in sys.argv:
        import mujoco.viewer
        seek(0)
        with mujoco.viewer.launch_passive(model, data) as view:
            view.cam.lookat[:] = [0, 0, .73]
            view.cam.distance = 2.1
            view.cam.azimuth = 147
            view.cam.elevation = -11
            t0 = time.perf_counter()
            while view.is_running():
                idx = int((time.perf_counter() - t0)*25) % len(recording['t'])
                with view.lock():
                    seek(idx)
                view.sync()
                time.sleep(.009)
