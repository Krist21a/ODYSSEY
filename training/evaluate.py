"""Matched, deterministic G1 holdout evaluation. Run from training/ with --run RUN_DIR."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

import mujoco as mj
import numpy as np

POLICIES = ('fixed', 'initial', 'trained')
LABEL = dict(fixed='固定站姿', initial='初始网络', trained='已训练')
NAMES = ('pelvis', 'torso_link',
         'left_hip_pitch_link', 'left_knee_link', 'left_ankle_roll_link',
         'right_hip_pitch_link', 'right_knee_link', 'right_ankle_roll_link',
         'left_shoulder_pitch_link', 'left_elbow_link', 'left_wrist_yaw_link',
         'right_shoulder_pitch_link', 'right_elbow_link', 'right_wrist_yaw_link')
POINTS = NAMES + ('head_mesh_center', 'left_heel', 'left_toe', 'right_heel', 'right_toe')
RULE = dict(tilt_deg=5., rotation_rad_s=.5, continuous_s=.20, contact='both')


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Recorder:
    """Recompute contacts at aligned, post-integration poses in a separate MjData."""
    def __init__(self, model):
        self.m = model
        self.d = mj.MjData(model)
        self.bodies = np.array([model.body(name).id for name in NAMES])
        self.foot_ids = self.bodies[[4, 7]]
        self.head = int(np.flatnonzero(
            (model.geom_type == mj.mjtGeom.mjGEOM_MESH) &
            (model.geom_dataid == model.mesh('head_link').id))[0])
        self.soles = []
        for body in self.foot_ids:
            g = np.flatnonzero((model.geom_bodyid == body) &
                               (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE))
            assert len(g) == 4
            self.soles.extend(g[np.argsort(model.geom_pos[g, 0])].reshape(2, 2))
        self.soles = np.asarray(self.soles)

    def begin(self):
        self.log = collections.defaultdict(list)
        self.idx, self.pairs, self.xyz, self.dist = [0], [], [], []

    def record(self, actual, action, pushed, slip, reward):
        m, d, log = self.m, self.d, self.log
        d.qpos[:] = actual.qpos
        d.qvel[:] = actual.qvel
        d.time = actual.time
        mj.mj_fwdPosition(m, d)
        pairs = d.contact.geom.copy()
        self.pairs.append(pairs)
        self.xyz.append(d.contact.pos.copy())
        self.dist.append(d.contact.dist.copy())
        self.idx.append(self.idx[-1] + d.ncon)
        ids = m.geom_bodyid[pairs]
        other = ids[ids[:, 0] == 0, 1].tolist() + ids[ids[:, 1] == 0, 0].tolist()
        foot = [int(i) in other for i in self.foot_ids]
        pts = np.concatenate((d.xpos[self.bodies], d.geom_xpos[self.head:self.head+1],
                              d.geom_xpos[self.soles].mean(axis=1)))
        tilt = math.acos(float(np.clip(d.xmat[self.bodies[0], 8], -1, 1)))
        log['sim_time'].append(d.time)
        log['qpos'].append(actual.qpos.copy())
        log['qvel'].append(actual.qvel.copy())
        log['ctrl'].append(actual.ctrl.copy())
        log['action'].append(action.copy())
        log['pushed'].append(pushed)
        log['contact'].append(foot)
        log['points'].append(pts)
        log['tilt_rad'].append(tilt)
        log['slip_m'].append(slip)
        log['reward'].append(reward)

    def finish(self):
        a = {k: np.asarray(v) for k, v in self.log.items()}
        a['time'] = a['sim_time'] - a['sim_time'][0]
        a['contact_offsets'] = np.asarray(self.idx)
        a['contact_geom'] = np.concatenate(self.pairs)
        a['contact_pos'] = np.concatenate(self.xyz)
        a['contact_dist'] = np.concatenate(self.dist)
        a['point_names'] = np.asarray(POINTS)
        for k in ('time', 'qpos', 'qvel', 'ctrl', 'action', 'tilt_rad', 'slip_m', 'points'):
            if not np.isfinite(a[k]).all():
                raise RuntimeError(f'Non-finite {k}')
        return a


def recovery(trace, push, fell, dt):
    if not push:
        return 'unperturbed', None
    hit = np.flatnonzero(trace['pushed'])
    if not len(hit):
        return ('fall_before_push' if fell else 'not_exposed'), None
    if fell:
        return 'fall', None
    post = int(hit[-1])
    settled = ((trace['tilt_rad'] <= np.deg2rad(RULE['tilt_deg'])) &
               (np.linalg.norm(trace['qvel'][:, 3:6], axis=1) <= RULE['rotation_rad_s']) &
               trace['contact'].all(axis=1))
    width = int(math.ceil(RULE['continuous_s'] / dt - 1e-8)) + 1
    if len(settled) - post >= width:
        stable = np.lib.stride_tricks.sliding_window_view(settled[post:], width).all(axis=1)
        if stable.any():
            j = post + int(np.argmax(stable)) + width - 1
            return 'recovered', round(float(trace['time'][j] - trace['time'][post]), 7)
    return 'right_censored', None


def episode(env, recorder, policy, kind, gravity, seed, push, horizon, out):
    obs = env.reset(seed=seed, push=push)
    scenario = json.loads(encode(env.scenario))
    state = hashlib.sha256(env.data.qpos.tobytes() + env.data.qvel.tobytes() +
                           np.asarray(obs).tobytes() + encode(scenario).encode()).hexdigest()
    recorder.begin()
    recorder.record(env.data, np.zeros(env.act_dim, np.float32), False, 0., 0.)
    for _ in range(horizon):
        act = np.asarray(policy(obs), dtype=np.float32)
        if act.shape != (env.act_dim,) or not np.isfinite(act).all():
            raise ValueError(f'Invalid action returned by {kind}')
        obs, reward, terminated, truncated, info = env.step(act)
        recorder.record(env.data, act, bool(info['pushed']), float(info['slip']), float(reward))
        if terminated or truncated:
            break
    else:
        raise RuntimeError('Horizon reached without termination or timeout')
    t = recorder.finish()
    t['terminated'], t['truncated'] = bool(terminated), bool(truncated)
    t['reason'] = str(info['reason'])
    t['seed'], t['gravity'], t['policy'], t['scenario'] = seed, gravity, kind, encode(scenario)
    t['control_dt'] = env.dt
    t['initial_sha256'] = state
    hit = np.flatnonzero(t['pushed'])
    if len(hit):
        assert push
    duration = float(t['time'][-1])
    status, sec = recovery(t, push, bool(terminated), env.dt)
    name = f'traces/g{gravity:g}_{seed}_{kind}.npz'
    np.savez_compressed(out / name, **t)
    return dict(policy=kind, gravity=gravity, push=push, seed=seed, survived=int(not terminated),
                terminated=bool(terminated), truncated=bool(truncated), reason=t['reason'],
                duration_s=round(duration, 7), steps=len(t['time']) - 1,
                recovery_status=status, recovery_s=sec,
                slip_mm=round(1000 * float(t['slip_m'].sum()), 6),
                peak_tilt_deg=round(math.degrees(float(t['tilt_rad'].max())), 4),
                push_frames=len(hit), impulse_ns=scenario.get('push_impulse', 0) if push else 0.,
                angle_rad=scenario.get('push_angle', 0.) if push else None,
                scheduled_start=scenario.get('push_start') if push else None,
                scheduled_steps=scenario.get('push_steps', 0) if push else 0,
                initial_sha256=state, trace=name)


def summarize(rows):
    groups, pairs, examples = [], [], []
    for gravity in (9.81, 4.0):
        for push in (False, True):
            group = [r for r in rows if r['gravity'] == gravity and r['push'] == push]
            sets = {}
            for kind in POLICIES:
                samples = [r for r in group if r['policy'] == kind]
                sets[kind] = {r['seed']: r for r in samples}
                recoveries = [r['recovery_s'] for r in samples if r['recovery_s'] is not None]
                falls = [r for r in samples if r['terminated']]
                if falls:
                    examples.append(falls[0])
                groups.append(dict(gravity=gravity, push=push, policy=kind, n=len(samples),
                                   survived=len(samples)-len(falls), falls=len(falls),
                                   survival_rate=mean(r['survived'] for r in samples),
                                   fall_reasons=dict(collections.Counter(r['trigger'] for r in falls)),
                                   recovery_counts=dict(collections.Counter(
                                       r['recovery_status'] for r in samples)),
                                   recovered=len(recoveries),
                                   recovery_median_s=median(recoveries) if recoveries else None,
                                   mean_slip_mm=mean(r['slip_mm'] for r in samples),
                                   mean_slip_mm_s=sum(r['slip_mm'] for r in samples) /
                                                  sum(r['duration_s'] for r in samples),
                                   mean_peak_tilt_deg=mean(r['peak_tilt_deg'] for r in samples)))
            for baseline in ('fixed', 'initial'):
                a, b = sets['trained'], sets[baseline]
                assert a.keys() == b.keys()
                delta = [a[k]['survived'] - b[k]['survived'] for k in a]
                pairs.append(dict(gravity=gravity, push=push, baseline=baseline, n=len(delta),
                                  trained_only=delta.count(1), baseline_only=delta.count(-1),
                                  ties=delta.count(0), survival_delta_pp=100*mean(delta)))
    return groups, pairs, examples

def report(meta):
    lines = ['# G1 空地站立与恢复 · 配对留出试跑', '',
             '[逐帧回放](replay.html)　[回合明细](episodes.csv)　[机器可读结果](summary.json)', '',
             f"每个重力条件有扰 {meta['n_push']} 组、无扰 {meta['n_quiet']} 组。每组共用起始姿态、种子和扰动计划，"
             '核对初始状态摘要后计分。固定站姿使用零偏置，两份网络均使用各自检查点的归一化与确定性动作。'
             '9.81 m/s² 是训练重力，4 m/s² 为均匀低重力迁移。', '',
             '|重力 m/s²|扰动|策略|存活 / 样本|存活率|跌倒|恢复数|删失|恢复中位 s|平均足滑 mm|足滑 mm/s|',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in meta['groups']:
        t = '—' if g['recovery_median_s'] is None else f"{g['recovery_median_s']:.2f}"
        counts = g['recovery_counts']
        r, c = (g['recovered'], counts.get('right_censored', 0)) if g['push'] else ('—', '—')
        lines.append(f"|{g['gravity']:g}|{'有' if g['push'] else '无'}|{LABEL[g['policy']]}|"
                     f"{g['survived']}/{g['n']}|{g['survival_rate']:.1%}|{g['falls']}|{r}|{c}|{t}|"
                     f"{g['mean_slip_mm']:.2f}|{g['mean_slip_mm_s']:.2f}|")
    lines += ['', '## 同一序列的成败变化', '',
              '|重力|扰动|对照|仅训练后存活|仅对照存活|两者同结局|存活率差（百分点）|',
              '|---|---|---|---:|---:|---:|---:|']
    for p in meta['paired']:
        lines.append(f"|{p['gravity']:g}|{'有' if p['push'] else '无'}|{LABEL[p['baseline']]}|"
                     f"{p['trained_only']}|{p['baseline_only']}|{p['ties']}|{p['survival_delta_pp']:+.2f}|")
    lines += ['', '## 失败样例', '', '每个出现失败的条件与策略列出最小种子的跌倒。所有回合均保留。', '']
    for row in meta['first_failures']:
        lines.append(f"- {row['gravity']:g} m/s²，{'有扰' if row['push'] else '无扰'}，"
                     f"{LABEL[row['policy']]}，种子 [{row['seed']}]({row['trace']})，"
                     f"{row['duration_s']:.2f} s 时跌倒，峰值倾角 {row['peak_tilt_deg']:.1f}°，"
                     f"末帧骨盆高 {row['end_height_m']:.3f} m，触发项为{row['trigger']}。")
    if not meta['first_failures']:
        lines.append('本批未观察到跌倒。')
    lines += ['', '## 口径与局限', '',
              f"- 每回合上限 {meta['horizon']} 个控制步，每步 {meta['dt_s']*1000:g} ms。存活指到达上限且未触发环境的跌倒终止。"
              '骨盆低于 0.58 m 或倾角超过 0.78 rad 时判定跌倒。列出的存活率包含预定推力前已跌倒的回合。',
              '- 仅在存活且实际受扰回合中，自最后一次施力结束起，寻找骨盆倾角 ≤ 5°、角速度模 ≤ 0.5 rad/s、'
              '左右足同时与地面接触连续达到 0.20 s 的首个确认时刻。恢复时间从施力结束算至确认时刻。'
              '到期尚未确认的回合右删失，跌倒单列为失败。中位数仅在已确认样本中计算。无扰不计恢复。',
              '- 足滑按相邻控制时刻均接触地面的足底碰撞球中心水平位移，先取同脚均值，再取双脚均值并累加。'
              '悬空脚计零。转动也可能改变该代理量。提前跌倒会缩短累计时间，同时列出总位移除以总观察时长。',
              '- 本次只检查一轮策略与限定种子，不能证明泛化、行走或硬件安全性。',
              '', '## 轨迹字段', '',
              'NPZ 文件可用 NumPy 以 allow_pickle=False 读取。time、sim_time 单位为秒，qpos、qvel、ctrl 使用原模型顺序。'
              '第 0 帧为重置状态，第 k 帧的 action、ctrl、pushed、reward、slip_m 对应抵达该帧的控制区间。'
              'scenario 为 JSON，含预定扰动。contact 为左右足接触布尔量。每帧接触由独立 MjData 按该帧姿态重算，'
              '以 contact_offsets[k] 到 contact_offsets[k+1] 切片读取 contact_geom、contact_pos、contact_dist。'
              'points 保留关节等世界坐标，名称见 point_names。reason、terminated、truncated 为回合结局。']
    return '\n'.join(lines) + '\n'


def evaluate(env_factory, policies, out, n, quiet, seed, horizon, provenance=None):
    (out / 'traces').mkdir(parents=True, exist_ok=True)
    rows = []
    for gravity in (9.81, 4.0):
        env = env_factory(gravity=gravity, horizon=horizon)
        recorder = Recorder(env.model)
        for idx in range(n + quiet):
            paired = []
            for kind in POLICIES:
                r = episode(env, recorder, policies[kind], kind, gravity,
                            seed+idx, idx < n, horizon, out)
                r['end_height_m'] = round(float(env.data.qpos[2]), 6)
                trigger = []
                if env.data.qpos[2] < .58:
                    trigger.append('骨盆高度')
                if env.data.xmat[env.model.body('pelvis').id, 8] < math.cos(.78):
                    trigger.append('倾角')
                r['trigger'] = ('、'.join(trigger) or r['reason']) if r['terminated'] else ''
                paired.append(r)
            if len({r['initial_sha256'] for r in paired}) != 1:
                raise ValueError(f"Unpaired initial states at g={gravity} seed={seed+idx}")
            rows.extend(paired)
        print(f'Evaluated g={gravity}, {len(rows)} episodes total', flush=True)
    groups, pairs, examples = summarize(rows)
    meta = dict(groups=groups, paired=pairs, first_failures=examples,
                n_push=n, n_quiet=quiet, seed_start=seed, seed_end=seed+n+quiet-1,
                horizon=horizon, dt_s=env.dt, sim_dt_s=env.model.opt.timestep,
                recovery_rule=RULE, mujoco=mj.__version__, provenance=provenance or {},
                paired_initial_states_verified=True, episodes=len(rows),
                evaluation_steps=sum(r['steps'] for r in rows))
    with (out / 'episodes.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / 'summary.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False,
                                                  allow_nan=False), encoding='utf8')
    (out / 'report.md').write_text(report(meta), encoding='utf8')
    from replay import build
    build(out)
    return meta


def main():
    from g1_env import G1Env
    from ppo import load_policy
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--n', type=int, default=24)
    cli.add_argument('--quiet', type=int, default=4)
    cli.add_argument('--seed', type=int, default=900000)
    cli.add_argument('--horizon', type=int, default=200)
    args = cli.parse_args()
    if args.n < 1 or args.quiet < 4 or args.seed < 900000 or args.horizon <= 0:
        cli.error('Expected n>=1, quiet>=4, seed>=900000, horizon>0')
    root = Path(__file__).resolve().parent
    files = [args.run / 'initial.pt', args.run / 'latest.pt', root / 'g1_env.py',
             root / 'ppo.py', root.parent / 'ASTERIA/assets/unitree_g1/g1.xml',
             root / 'evaluate.py', root / 'replay.py']
    files.extend(p.with_suffix('.npz') for p in files[:2])
    hashes = {f.name: sha(f) for f in files if f.is_file()}
    policies = dict(fixed=lambda obs: np.zeros(29, dtype=np.float32),
                    initial=load_policy(files[0]), trained=load_policy(files[1]))
    if any(sha(f) != hashes[f.name] for f in files[:2] + files[-2:] if f.is_file()):
        raise RuntimeError('Checkpoints changed during evaluation startup')
    meta = evaluate(G1Env, policies, args.run / 'eval', args.n, args.quiet,
                    args.seed, args.horizon, dict(sha256=hashes, numpy=str(np.__version__)))
    for g in meta['groups']:
        print(f"{g['gravity']:4g} push={g['push']!s:5s} {g['policy']:8s} "
              f"survived {g['survived']}/{g['n']} recovered {g['recovered']} "
              f"slip {g['mean_slip_mm']:.2f} mm")
    print(args.run / 'eval' / 'report.md')


if __name__ == '__main__':
    main()
