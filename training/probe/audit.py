"""Diagnose finite permutation effects without changing the original train/test sets."""
from fit_gru import (ROOT, torch, nn, np, json, H, LR, BATCH, EPOCHS, WEIGHT_SEED, COUNTS,
                     sample, encode, predict, Observer, pair_score)


def random_pair_fit(data, labels, parent, mask):
    y = labels ^ mask[parent]
    torch.manual_seed(WEIGHT_SEED)
    rng = np.random.default_rng(WEIGHT_SEED + 100)
    net = Observer(True)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()
    y = torch.tensor(y, dtype=torch.float32)
    for _ in range(EPOCHS):
        for idx in np.array_split(rng.permutation(len(data)), len(data)//BATCH):
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(data[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return net


def main():
    with np.load(ROOT / "fixture.npz", allow_pickle=False) as files:
        bank = files["bank"]
    train = sample(bank, "pulse_04", "train")
    enc = encode(train[0], True)
    test = sample(bank, "pulse_04", "test")
    x, y, groups = test
    # Alternate test-world assignment is independently sampled once, never used in training.
    test_seed = 917203
    flip = np.random.default_rng(test_seed).integers(0, 2, COUNTS["test"])
    target = y ^ flip[groups]
    result = {"independent_test_flip_seed": test_seed, "label_only_negative": {},
              "baseline_duplicate_sensor_negative": {}, "refits": []}
    for tag, wrist in (("wrist", True), ("kinematics", False), ("scrambled_audit", True)):
        net = Observer(wrist)
        net.load_state_dict(torch.load(ROOT/(tag+".pt"), weights_only=True, map_location="cpu")["model"])
        _, p = predict(net, test, wrist)
        check = pair_score(p>.5, target, groups)
        check["mean_abs_margin"] = float(np.abs(p-.5).mean())
        result["label_only_negative"][tag] = check
        # Replace both mass branches with the *same* sensor record per parent.
        ordered = np.argsort(groups, kind="stable").reshape(-1, 2)
        clone = x[ordered[:, 0]][groups]
        cloned_scores, cloned_p = predict(net, (clone, y, groups), wrist)
        assert np.max(np.abs(np.diff(cloned_p[ordered], axis=1))) < 2.e-6
        assert cloned_scores["balanced_accuracy"] == .5
        result["baseline_duplicate_sensor_negative"][tag] = cloned_scores
    for seed in range(1903, 1911):
        # Report both masks, even the extreme cases. Keep other RNG streams fixed.
        mask = np.random.default_rng(seed).integers(0, 2, COUNTS["train"])
        for invert in (False, True):
            flip_train = mask ^ int(invert)
            model = random_pair_fit(enc, train[1], train[2], flip_train)
            score, p = predict(model, test, True)
            entry = {"seed": seed, "complement": invert, "fit_label_agreement": float((flip_train==0).mean()),
                     "true_label_BA": score["balanced_accuracy"], "true_label_brier": score["brier"],
                     "independent_target_BA": float(np.mean((p>.5)==target)),
                     "mean_abs_margin": float(np.abs(p-.5).mean())}
            result["refits"].append(entry)
            print(seed, invert, entry["true_label_BA"],entry["independent_target_BA"],flush=True)
    values = result["refits"]
    r = {k: np.array([q[k] for q in values]) for k in
         ("fit_label_agreement", "true_label_BA", "independent_target_BA", "mean_abs_margin")}
    original = json.loads((ROOT / "gru.json").read_text(encoding="utf8"))
    assert r["true_label_BA"][0] == original["models"]["scrambled_audit"]["test"][0]["balanced_accuracy"]
    result["summary"] = {
        "conditions":len(values), "seeds": 8, "updates_per_fit": EPOCHS*2*COUNTS["train"]//BATCH,
        "true_BA_range": [float(r["true_label_BA"].min()), float(r["true_label_BA"].max())],
        "mean_true_BA": float(r["true_label_BA"].mean()),
        "mean_independent_target_BA": float(r["independent_target_BA"].mean()),
        "correlation_train_agreement_true_BA":float(np.corrcoef(r["fit_label_agreement"],r["true_label_BA"])[0,1]),
        "mean_abs_probability_margin": float(r["mean_abs_margin"].mean())}
    print(result["summary"], result["label_only_negative"])
    (ROOT/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
