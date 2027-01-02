"""Build an offline, synchronized MuJoCo replay. No policy execution or integration."""
import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from g1_env import G1Env

ASSET = HERE.parents[1] / "ASTERIA" / "assets" / "unitree_g1"


def blob(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode("ascii")


def visual_model(m):
    """Visually simplify the original 35 STL shells by vertex clustering, in body coordinates."""
    vertices, indices, parts = [], [], []
    offset = count = 0
    for i in np.flatnonzero(m.geom_group == 2):
        mesh = m.geom_dataid[i]
        start, length = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        v = m.mesh_vert[start:start+length].astype(float)
        first, n = m.mesh_faceadr[mesh], m.mesh_facenum[mesh]
        tri = m.mesh_face[first:first+n]
        cell = np.clip(np.ptp(v, axis=0).max() * .028, .0035, .010)
        keys, groups = np.unique(np.rint(v / cell).astype(int), axis=0, return_inverse=True)
        groups = groups.reshape(-1)
        points = np.zeros((len(keys), 3))
        np.add.at(points, groups, v)
        points /= np.bincount(groups)[:, None]
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, m.geom_quat[i])
        points = points @ rot.reshape(3, 3).T + m.geom_pos[i]
        a, b, c = groups[tri].T
        faces = groups[tri][(a != b) & (b != c) & (a != c)]
        if not len(faces):
            continue
        faces = faces[np.unique(np.sort(faces, axis=1), axis=0, return_index=True)[1]]
        f = points[faces]
        nf = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
        normals = np.zeros_like(points)
        for k in range(3):
            np.add.at(normals, faces[:, k], nf)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        vertices.append(np.rint(np.column_stack((points * 10000, normals * 32767))))
        indices.append(faces + offset)
        brightness = float(m.mat_rgba[m.geom_matid[i], 0])
        parts.append([int(m.geom_bodyid[i])-1, count, int(faces.size), brightness > .4])
        count += int(faces.size)
        offset += len(points)
    if offset > 65535:
        raise ValueError("Reduced vertex buffer exceeds the 16-bit index range")
    head = np.flatnonzero((m.geom_dataid == m.mesh("head_link").id) & (m.geom_group == 2))[0]
    return dict(v=blob(np.vstack(vertices), '<i2'), i=blob(np.vstack(indices), '<u2'),
                parts=parts, nbody=m.nbody-1, head=m.geom_pos[head].tolist(),
                ids={m.body(i).name:i-1 for i in range(1,m.nbody)})


def track_data(path, item, m, d):
    with np.load(path, allow_pickle=False) as f:
        t = np.asarray(f["time"], float)
        if (t.ndim != 1 or not len(t) or not np.isfinite(t).all() or
                abs(t[0]) > 1e-6 or (np.diff(t) < 1e-6).any()):
            raise ValueError(f"{path} must start at 0 and have strictly increasing times")
        def get(name, *dims):
            a = np.asarray(f[name], float)
            if a.shape != (len(t), *dims) or not np.isfinite(a).all():
                raise ValueError(f"Unexpected shape or nonfinite {name} in {path}")
            return a
        q = get('qpos',m.nq)
        vel = get('qvel',m.nv)
        force, cmd = get('push',2), get('cmd',2)
        feet, touch = get('feet',2,3), get('contact',2)
    # Retain every sample. Body translations relative to the pelvis are quantized to 0.1 mm.
    pose = np.empty((len(t),m.nbody-1,7))
    root = np.empty((len(t),3,3))
    pelvis = m.body("pelvis").id
    for j, p in enumerate(q):
        d.qpos[:] = p
        mj.mj_kinematics(m,d)
        pose[j,:,:3] = (d.xpos[1:]-p[:3])*10000
        pose[j,:,3:] = d.xquat[1:]*32767
        root[j] = d.xmat[pelvis].reshape(3,3)
    if not np.isfinite(pose).all() or np.max(abs(pose)) > 32767.5:
        raise ValueError(f"Cannot encode joint transform in {path}")
    yaw = np.unwrap(np.arctan2(root[:,1,0],root[:,0,0]))
    tilt = np.arccos(np.clip(root[:,2,2], -1,1))
    speed = np.cos(yaw)*vel[:,0]+np.sin(yaw)*vel[:,1]
    # Vertical angular velocity is not exactly the derivative of heading for a tilted body.
    yaw_rate = np.gradient(yaw, t) if len(t) > 1 else np.zeros_like(t)
    signals = np.column_stack((q[:,:3],yaw,tilt,speed,yaw_rate,force,cmd,
                               feet.reshape(len(t),6),touch))
    return dict(label=str(item["label"]), result=str(item.get("result","")), source=item["path"],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                time=np.rint(t*1000000).astype(int).tolist(), stride=signals.shape[1],
                signals=blob(signals,'<f4'), pose=blob(np.rint(pose),'<i2'))


def build(source):
    source = Path(source).resolve()
    config = json.loads(source.read_text(encoding="utf-8-sig"))
    m = G1Env().model
    d = mj.MjData(m)
    model = visual_model(m)
    cases = []
    for case in config["cases"]:
        if len(case["tracks"]) not in (2,3):
            raise ValueError("Provide two or three tracks per comparison")
        tracks = [track_data(source.parent / tr["path"],tr,m,d) for tr in case["tracks"]]
        with np.load(source.parent/case['tracks'][0]['path'],allow_pickle=False) as src:
            from scores import goal, layout
            s=json.loads(str(src['scenario']))
            stub=np.repeat(src['track'][:1],s['n']+1,axis=0)
            ref=goal(s,stub)[:,:2].round(5).tolist()
        cases.append(dict(title=str(case["title"]),note=str(case.get("note","")),tracks=tracks,course=layout(s['terrain']),goal=ref,mu=s['mu'],gravity=s['g']))
    if not cases:
        raise ValueError("No comparison cases in gallery")
    payload = json.dumps(dict(cases=cases,model=model,license=(ASSET/'LICENSE').read_text(encoding='utf8')),
                         ensure_ascii=False, separators=(',',':'), allow_nan=False).replace('</','<\\/')
    page = (HERE/"viewer.html").read_text(encoding='utf8').replace('/*DATA*/null',payload)
    out = source.with_name("replay.html")
    out.write_text(page,encoding='utf8')
    print(f"{len(cases)} comparisons, {len(model['parts'])} visual shells, "
          f"{sum(g[2] for g in model['parts'])//3} triangles -> {out}")
    return out


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('gallery', type=Path)
    build(cli.parse_args().gallery)
