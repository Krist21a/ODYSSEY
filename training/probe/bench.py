"""P2a. A motion-controlled 1D fixture with a reaction force readout.

This step requires only NumPy and MuJoCo. Use the actual guide speed differences
for estimation. Mass/tension and inverse dynamics are confined to fixture generation.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
G = 4.0
WORLDS = [(2.0, 2.0), (5.0, 14.0)]
DT = .01
N = 100
STATIC = 50
DELAY = 2
SEEDS = {"train": 4712087, "dev": 5732087, "test": 6812087, "permutations": 7312087}
COUNTS = {"train": 256, "dev": 64, "test": 128}
CASES = ("static", "pulse_02", "pulse_04", "compensated", "partial_50")
AMPLITUDE = dict(zip(CASES, (0., .2, .4, .4, .4)))
COMPENSATION = dict(zip(CASES, (0., 0., 0., 1., .5)))
VISIBLE = ("position_m", "velocity_m_s", "synthetic_wrist_N")


def fixture(mass, tension_0, amplitude, compensation, hz):
    import mujoco as mj
    xml = f"""
    <mujoco model="vertical_load">
      <option timestep="{1 / hz}" gravity="0 0 -4" integrator="Euler"/>
      <worldbody>
        <body name="box">
          <joint type="slide" axis="0 0 1" damping="0"/>
          <geom type="box" size="0.15 0.15 0.1" mass="{mass}"/>
        </body>
      </worldbody>
    </mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(model)
    k = hz // 100
    # First half-second settles before the first recorded sample.
    frames = np.zeros((150, 5), dtype=np.float64)
    frames[100:112, 0] = amplitude
    frames[112:136, 0] = -amplitude
    frames[136:148, 0] = amplitude
    for i, cmd in enumerate(frames[:, 0]):
        if cmd == 0.0:
            cmd = 0.0  # remove signed zeros
        force_sum = 0.
        for _ in range(k):
            # Ideal, stiff prescribed motion. The inverse-dynamic drive
            # is inaccessible to observers except for the defined force channel.
            d.qacc[0] = cmd
            mj.mj_inverse(model, d)
            tension = tension_0 + compensation * mass * cmd
            hand = float(d.qfrc_inverse[0]) - tension
            d.qfrc_applied[0] = hand + tension
            mj.mj_step(model, d)
            force_sum += hand
        frames[i, 1:] = (d.qpos[0], d.qvel[0], force_sum / k, tension)
    assert not d.warning.number.any()
    assert np.isfinite(frames).all() and frames[:, 4].min() > 0
    data = frames[50:].copy()
    measured = np.diff(data[:, 2], prepend=0.) / DT
    assert np.max(abs(measured - data[:, 0])) < 1.e-10
    assert np.max(abs(data[:, 3] - (mass * (G + measured) - data[:, 4]))) < 1.e-10
    assert abs(data[-1, 1]) + abs(data[-1, 2]) < 1.e-10
    assert abs(data[:, 1]).max() <= .010
    return data


def build_bank(hz):
    # [condition, probe direction, mass branch, time, privileged reference field].
    return np.array([[[fixture(m, t, sign*AMPLITUDE[case], COMPENSATION[case], hz)
                      for m, t in WORLDS] for sign in (1, -1)] for case in CASES])


def features(records, with_force):
    return np.stack([records[k] for k in VISIBLE[:3 if with_force else 2]], axis=-1)


def sample(bank, case, split, noise=.25, delay_ms=20):
    """The unit for splitting and label shuffles is a light/heavy parent pair."""
    assert delay_ms in (0, 20, 60)
    n = COUNTS[split]
    streams = np.random.SeedSequence(SEEDS[split]).spawn(5)
    motion, nuisance, force, encoder, permute = (np.random.default_rng(s) for s in streams)
    parent = np.repeat(np.arange(n), 2)
    label = np.tile([0, 1], n)
    signs = motion.integers(0, 2, n)[parent]
    clean = bank[CASES.index(case), signs, label, :, 1:4]
    # Eliminate sub-resolution solver fingerprints before adding independent readout noise.
    q = np.round(clean[:, :, 0], 6) + encoder.normal(0., 5.e-6, (2*n, N))
    v = np.round(clean[:, :, 1], 6) + encoder.normal(0., 5.e-5, (2*n, N))
    index = np.maximum(np.arange(N) - delay_ms // 10, 0)
    f = np.round(clean[:, index, 2], 5) + noise * force.standard_normal((2*n, N))
    records = {VISIBLE[0]: q, VISIBLE[1]: v, VISIBLE[2]: f,
               "appearance": nuisance.integers(0, 2, 2*n), "id": nuisance.permutation(2*n),
               "target": label, "direction": signs, "seed": SEEDS[split]}
    x = features(records, True)
    # Deliberately swap display and target metadata while keeping sensors unchanged.
    altered = dict(records, appearance=1-records["appearance"], id=records["id"][::-1],
                   target=1-label, seed=-1, direction=1-signs)
    assert np.array_equal(x, features(altered, True))
    assert np.array_equal(x[:, :, :2], features(altered, False))
    # Neither ordering nor the mother ID enters the model. Only labels go to the scorer.
    order = permute.permutation(2*n)
    return x[order], label[order], parent[order]


def estimate(x, assumed_lag=DELAY):
    # Causal pairing. A delayed force reading corresponds to an earlier velocity increment.
    a = np.diff(x[:, :, 1], axis=1) / DT
    if assumed_lag:
        a = a[:, :-assumed_lag]
    f = x[:, 1+assumed_lag:, 2]
    a = a - a.mean(axis=1, keepdims=True)
    f = f - f.mean(axis=1, keepdims=True)
    exciting = np.sqrt(np.mean(a*a, axis=1)) > .05
    m = (a * f).sum(axis=1) / np.maximum((a*a).sum(axis=1), 1.e-12)
    residual = np.sqrt(((f - a*m[:, None])**2).mean(axis=1))
    return m, residual, exciting


def pair_score(pred, labels, groups):
    # Conditional sign-flip permutation preserving all pair-level dependence.
    ordered = np.argsort(groups, kind='stable')
    assert np.all(labels[ordered].reshape(-1, 2).sum(axis=1) == 1)
    truth = (pred == labels)[ordered].reshape(-1, 2).mean(axis=1)
    centered = truth - .5
    rng = np.random.default_rng(SEEDS["permutations"])
    shuffled = rng.choice([-1, 1], size=(4095, len(centered))) @ centered
    return {"balanced_accuracy": float(truth.mean()),
            "p_above_chance": float((1 + np.sum(shuffled >= centered.sum())) / 4096)}


def evaluate_slope(x, y, parent, lag):
    mass, residual, valid = estimate(x, lag)
    assert valid.all() or (~valid).all()
    stats = {"residual_rms_N": float(residual.mean()), "valid": int(valid.sum()),
             "mean_estimate_kg": None, "mae_kg": None}
    if valid.all():
        stats.update(mean_estimate_kg=[float(mass[y == k].mean()) for k in (0, 1)],
                     mae_kg=float(np.mean(abs(mass - (2+3*y)))))
    # If no excitation, choose a fixed prior for the BA diagnostic and abstain on mass.
    stats.update(pair_score((mass > 3.5) & valid, y, parent))
    return stats


def main():
    import mujoco as mj
    bank = build_bank(500)
    fine = build_bank(1000)
    clean = np.round(bank[:, :, :, :, 1:4], 6)
    # Full time series audit before independent sensor noise. Privileged data never enter x.
    assert np.array_equal(clean[:, :, 0, :, :2], clean[:, :, 1, :, :2])
    for i in (0, 3):
        assert np.array_equal(clean[i, :, 0], clean[i, :, 1])
    assert np.array_equal(clean[:, :, 0, :STATIC], clean[:, :, 1, :STATIC])
    drive = bank[2, 0]
    dv = (drive[:, 55, 2] - drive[:, 54, 2]) / DT
    assert np.allclose(dv, .4)
    assert np.allclose(drive[:, 55, 3], [6.8, 8.0])
    assert np.allclose(drive[:, 30, 3], 6.)
    dt_delta = abs(bank - fine).max(axis=(0, 1, 2, 3))
    assert dt_delta[1] < 2.5e-5 and dt_delta[2] < 1.e-10 and dt_delta[3] < 1.e-10
    # P0 development smoke test.
    dev = {case: evaluate_slope(*sample(bank, case, "dev"), DELAY) for case in CASES}
    tests = []
    for case in CASES:
        for noise in (0., .25, .75, 1.5):
            for lag in (0, 20, 60):
                data = sample(bank, case, "test", noise, lag)
                tests.append({"case": case, "sigma_N": noise, "lag_ms": lag,
                              "aligned": evaluate_slope(*data, lag//10),
                              "assume_20ms": evaluate_slope(*data, DELAY)})
    control = {}
    for frac in [0., .25, .5, .75, 1.]:
        z = [fixture(m, t, .4, frac, 500)[55, 3] for m, t in WORLDS]
        control[str(frac)] = {"force_N": z, "contrast_N": z[1]-z[0]}
    result = {"stage": "P2a E0a/E0b", "seeds": SEEDS, "n_pairs": COUNTS,
              "mujoco": mj.__version__, "numpy": np.__version__,
              "cases": CASES, "gravity_m_s2": G, "mass_kg_tension_N": WORLDS,
              "controller": "prescribed acceleration by inverse dynamics, vertical guide",
              "visible_fields": VISIBLE, "physics_Hz": 500, "observation_Hz": 100,
              "position_noise_m": 5.e-6, "speed_noise_m_s": 5.e-5,
              "sensor_window_s": [.5, 1.5], "median_static_N": np.median(drive[:, :50, 3], axis=1).tolist(),
              "measured_accel_m_s2": dv.tolist(), "force_N": drive[:, 55, 3].tolist(),
              "peak_displacement_mm": float(abs(drive[:, :, 1]).max()*1000),
              "max_return_error_m": float(abs(drive[:, -1, 1]).max()),
              "step_halving_max_change": dict(zip(("cmd", "q", "v", "F", "T"), dt_delta.tolist())),
              "audit_pass": ["paired clean static all channels", "paired guide kinematics all scenarios",
                             "paired full compensation all channels", "metadata swap"],
              "compensation_fraction": control, "development": dev, "test": tests}
    np.savez_compressed(ROOT / "fixture.npz", bank=bank, fine=fine, cases=CASES,
                        columns=["reference_m_s2", "guide_m", "guide_speed_m_s", "load_N", "tension_N"])
    (ROOT / "analytical.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print("Physical check", result["measured_accel_m_s2"], result["force_N"], result["peak_displacement_mm"])
    for x in tests:
        if x["sigma_N"] == .25 and x["lag_ms"] == 20:
            print(x["case"], x["aligned"])


if __name__ == "__main__":
    main()
