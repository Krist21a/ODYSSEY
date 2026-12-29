"""Diagnostic CPU GRUs for the vertical fixture. Run bench.py first."""
from bench import (ROOT, STATIC, COUNTS, DT, CASES, VISIBLE, SEEDS, sample, pair_score, np, json)
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
H = 12
EPOCHS = 8
BATCH = 64
LR = .009
RUNS = {
    "wrist": ("pulse_04", True, False),
    "kinematics": ("pulse_04", False, False),
    "static_audit": ("static", True, False),
    "compensated_audit": ("compensated", True, False),
    "scrambled_audit": ("pulse_04", True, True),
}
WEIGHT_SEED = 1703


def encode(x, wrist):
    # Fixed engineering scales. The derivative is causal and uses only noisy velocity.
    q, v = x[:, :, 0], x[:, :, 1]
    a = np.diff(v, axis=1, prepend=v[:, :1]) / DT
    channels = [q/.006, v/.05, a/.4]
    if wrist:
        force = x[:, :, 2]
        channels.append((force-force[:, :1])/1.5)
    return torch.tensor(np.stack(channels, axis=2), dtype=torch.float32, device="cpu")


class Observer(nn.Module):
    def __init__(self, wrist):
        super().__init__()
        self.gru = nn.GRU(4 if wrist else 3, H, batch_first=True)
        self.head = nn.Linear(H, 1)

    def forward(self, data):
        history, _ = self.gru(data)
        return self.head(history[:, STATIC:].mean(1)).squeeze(1)


@torch.no_grad()
def predict(net, data, wrist):
    net.eval()
    x, y, parents = data
    p = torch.sigmoid(net(encode(x, wrist))).numpy()
    assert np.isfinite(p).all()
    scores = pair_score(p > .5, y, parents)
    scores["brier"] = float(((y-p)**2).mean())
    scores["binary_posterior_mae_kg"] = float(np.mean(abs((2 + 3*p) - (2 + 3*y))))
    return scores, p


def run(bank, tag, trained_case, wrist, shuffle):
    torch.manual_seed(WEIGHT_SEED)
    rng = np.random.default_rng(WEIGHT_SEED + 100)
    x, y, pairs = sample(bank, trained_case, "train")
    if shuffle:
        y = y ^ np.random.default_rng(WEIGHT_SEED + 200).integers(0, 2, COUNTS["train"])[pairs]
    data = encode(x, wrist)
    labels = torch.tensor(y, dtype=torch.float32)
    net = Observer(wrist).cpu()
    initial = torch.cat([e.detach().flatten() for e in net.parameters()])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()
    losses = []
    updates = 0
    net.train()
    for epoch in range(EPOCHS):
        items = []
        for idx in np.array_split(rng.permutation(len(x)), len(x)//BATCH):
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(data[idx]), labels[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            updates += 1
            items.append(float(loss.detach()))
        losses.append(float(np.mean(items)))
    change = float(torch.norm(torch.cat([e.detach().flatten() for e in net.parameters()])-initial))
    assert updates > 0 and change > 0
    dev = sample(bank, trained_case, "dev")
    dev_metrics, check = predict(net, dev, wrist)
    path = ROOT / (tag + ".pt")
    torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(),
                "hidden_size": H, "use_force": wrist, "seed": WEIGHT_SEED,
                "epoch": EPOCHS, "updates": updates, "train_case": trained_case,
                "label_shuffle": shuffle, "learning_rate": LR}, path)
    fresh = Observer(wrist)
    fresh.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
    assert np.array_equal(predict(fresh, dev, wrist)[1], check)
    conditions = []
    for case in CASES if tag in ("wrist", "kinematics") else [trained_case]:
        metrics, _ = predict(fresh, sample(bank, case, "test"), wrist)
        conditions.append({"case": case, **metrics})
    sweep = []
    if tag == "wrist":
        for noise in (0., .25, .75, 1.5):
            for delay in (0, 20, 60):
                metrics, p = predict(fresh, sample(bank, "pulse_04", "test", noise, delay), wrist)
                sweep.append({"sigma_N": noise, "lag_ms": delay, **metrics})
    own = next(row for row in conditions if row["case"] == trained_case)
    print(tag, "updates", updates, "BA", own["balanced_accuracy"], "p", own["p_above_chance"], flush=True)
    return {"seed": WEIGHT_SEED, "trained_case": trained_case, "shuffled_labels": shuffle,
            "inputs": list(VISIBLE[:3 if wrist else 2]), "derived_channel": "backward difference of guide velocity",
            "n_parameters": initial.numel(), "state_file": path.name, "updates": updates,
            "parameter_l2_change": change, "mean_train_loss": losses, "validation": dev_metrics,
            "test": conditions, "test_sweep": sweep, "reload_identical": True}


def main():
    with np.load(ROOT / "fixture.npz", allow_pickle=False) as f:
        assert f["cases"].tolist() == list(CASES)
        bank = f["bank"]
    result = {"device": "cpu", "threads": torch.get_num_threads(), "torch": str(torch.__version__),
              "n_pairs": COUNTS, "seeds": SEEDS, "epochs": EPOCHS, "hidden": H,
              "initialization_seeds": [WEIGHT_SEED], "lr": LR, "batch": BATCH,
              "training_sigma_N": .25, "training_lag_ms": 20, "models": {}}
    for tag, args in RUNS.items():
        result["models"][tag] = run(bank, tag, *args)
    (ROOT/"gru.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
