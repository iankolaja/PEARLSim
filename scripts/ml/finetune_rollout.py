"""Stage 2: fine-tune a stage-1 model on k several steps ahead, training through its own rollouts.

    python scripts/ml/finetune_rollout.py OUT_DIR --from STAGE1_DIR --kind transformer|window [--epochs 100]
        [--horizon 10] [--batch-size 32] [--lr 3e-4] [--one-step-weight 1.0] [--device cpu]

Starts from a stage-1 run (train_forecaster.py for ``transformer``, train_window_model.py for ``window``) on the
same data and split (the run's own config). Each step samples rollout starts from the fit sequences, rolls the model
out ``--horizon`` steps under the true planned controls, feeding back its own predicted observables
(``rollout_training``), and penalises the k error at every horizon 0..H on own steps: the Gaussian NLL of the step
head for the transformer (its stage-1 loss), the MSE of standardised k for the window model (v1's loss). The stage-1
one-step loss on a random training batch is added with ``--one-step-weight`` so the other targets are kept.

Model selection: the mean |k error| at horizon H of rollouts on the validation sequences, as in stage 1. Checkpointed
every epoch to OUT_DIR/checkpoint.pt; a rerun with the same arguments resumes. Writes OUT_DIR/results.json,
model.pt (and pca.pkl / scalers.pkl, in the stage-1 formats) and evaluation_test.json.
"""

import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, HERE)

from evaluate_forecaster import errors_by_sequence, summarise  # noqa: E402
from train_forecaster import prepare, rollout_k_errors  # noqa: E402

from pearlsim.ml import features  # noqa: E402
from pearlsim.ml.rollout_training import rollout_starts, transformer_unroll, window_unroll  # noqa: E402


def load_stage1(path, kind, device):
    import torch

    results = json.load(open(os.path.join(path, "results.json")))
    saved = torch.load(os.path.join(path, "model.pt"), map_location=device, weights_only=False)
    pcas = pickle.load(open(os.path.join(path, "pca.pkl"), "rb"))
    if kind == "transformer":
        from pearlsim.ml.forecaster import TokenScaler, build_model

        c = saved["config"]
        model = build_model(len(saved["obs"]) + len(saved["ctrl"]), len(saved["obs"]), len(saved["step"]),
                            c["d_model"], c["heads"], c["layers"], max(c["chunk"], 8), c["dropout"])
        scaler = TokenScaler(**saved["scaler"])
    else:
        from train_window_model import build

        model = build(len(saved["ctrl"]) + len(saved["obs"]), len(saved["step"]) + len(saved["obs"]))
        scaler = pickle.load(open(os.path.join(path, "scalers.pkl"), "rb"))
    model.load_state_dict(saved["state_dict"])
    return results, saved, model.to(device), scaler, pcas


def check_pcas(saved_pcas, data_pcas):
    for prefix, pca in saved_pcas.items():
        if not np.allclose(pca.pca.components_, data_pcas[prefix].pca.components_, atol=1e-8):
            raise SystemExit(f"the {prefix} PCA refitted on the data differs from the stage-1 run's: different data")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("--from", dest="stage1", required=True)
    parser.add_argument("--kind", required=True, choices=["transformer", "window"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--steps-per-epoch", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None, help="default: 3e-4 (transformer), 1e-3 (window)")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--stride", type=int, default=10, help="validation/test rollout starts")
    parser.add_argument("--one-step-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    start_time = time.time()
    import torch

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    lr = args.lr or (3e-4 if args.kind == "transformer" else 1e-3)
    H = args.horizon
    results1, saved, model, scaler, pcas = load_stage1(args.stage1, args.kind, args.device)
    cfg = results1["config"]
    data = prepare(cfg)
    check_pcas(pcas, data["pcas"])
    obs, ctrl, step = saved["obs"], saved["ctrl"], saved["step"]
    fit_s, val_s, test_s = (data["by_split"][k] for k in ("fit", "validation", "test"))
    derive, baseline = data["derive"], data["baseline"]
    if derive is not None and ctrl != data["ctrl"]:
        raise SystemExit("the stage-1 run's control columns differ from the config's (k-infinity feature)")
    train_mean = float(np.mean(np.concatenate([s.own_frame()["keff_eos"].to_numpy() for s in fit_s])))
    arrays = [{"obs": s.frame[obs].to_numpy(np.float32), "ctrl": s.frame[ctrl].to_numpy(np.float32),
               "k": s.frame["keff_eos"].to_numpy(np.float32), "own": s.first_own_row} for s in fit_s]
    starts = rollout_starts(fit_s, H, stride=1, first=8)
    device = args.device

    # ---- one-step (stage-1) loss pieces
    if args.kind == "transformer":
        from pearlsim.ml import forecaster as fc

        tokens = fc.make_tokens(fit_s, obs, ctrl, step)
        fconf = fc.ForecasterConfig(**{**saved["config"], "device": device})
        y = np.concatenate(tokens.y)
        floor = torch.as_tensor((features.NoiseModel().sigmas(obs) * np.abs(y).mean(axis=0) / scaler.y_std) ** 2,
                                dtype=torch.float32, device=device)
        k_noise = results1.get("k_noise_pcm", 100.0)
        step_floor_np = np.zeros(len(step), np.float32)
        step_floor_np[0] = (k_noise / 1e5 / scaler.z_std[0]) ** 2
        step_floor = torch.as_tensor(step_floor_np, device=device)
        max_len = model.max_len
        context = results1["args"]["chunk"]

        def one_step_loss():
            sub = tokens.subset(rng.integers(0, len(tokens.x), fconf.batch_size))
            x, yy, z, valid, om, sm = (torch.as_tensor(a, device=device) for a in fc._chunks(sub, scaler, fconf.chunk, rng))
            loss, _ = fc._loss(model(x, padding=~valid), yy, z, om & valid, sm & valid, fconf, floor, step_floor)
            return loss

        def rollout_loss(batch):
            L = min(max_len - H, min(t0 for _, t0 in batch))
            ctx = torch.as_tensor(np.stack([np.concatenate([arrays[b]["obs"][t0 - L:t0], arrays[b]["ctrl"][t0 - L:t0]],
                                                           axis=1) for b, t0 in batch]), device=device)
            fut = torch.as_tensor(np.stack([arrays[b]["ctrl"][t0:t0 + H] for b, t0 in batch]), device=device)
            out = transformer_unroll(model, scaler, ctx, fut, len(obs), derive, baseline)
            mean, log_var = out[0], out[1]
            k = torch.as_tensor(np.stack([arrays[b]["k"][t0 - 1:t0 + H] for b, t0 in batch]), device=device)
            if baseline is not None:  # the model's first step quantity is k - k_phys
                k = k - out[2]
            mask = np.stack([np.arange(t0 - 1, t0 + H) >= arrays[b]["own"] for b, t0 in batch])
            z = ((k - float(scaler.z_mean[0])) / float(scaler.z_std[0])).float()
            return fc.gaussian_nll(mean[..., 0], log_var[..., 0], z,
                                   torch.as_tensor(mask, dtype=torch.float32, device=device), step_floor[0])

        def validation_score():
            return rollout_k_errors(model, scaler, val_s, obs, ctrl, H, args.stride, context, derive=derive,
                                    baseline=baseline)[-1]

        optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=fconf.weight_decay)
    else:
        from train_window_model import WINDOW, rollout_errors, windows_of

        from pearlsim.ml import train

        fit_w = windows_of(fit_s, ctrl, obs, step)
        p, c = scaler.inputs(fit_w.past, fit_w.future_controls)
        win = {"p": torch.as_tensor(p, device=device), "c": torch.as_tensor(c, device=device),
               "y": torch.as_tensor(scaler.targets(fit_w.targets), device=device),
               "m": torch.as_tensor(fit_w.mask.astype(np.float32), device=device)}
        rows = [np.concatenate([a["ctrl"], a["obs"]], axis=1) for a in arrays]

        def one_step_loss():
            idx = torch.as_tensor(rng.integers(0, len(fit_w), 1024), device=device)
            return train._loss(model(win["p"][idx], win["c"][idx]), win["y"][idx], win["m"][idx],
                               torch.ones(len(idx), device=device))

        def rollout_loss(batch):
            past = torch.as_tensor(np.stack([rows[b][t0 - WINDOW:t0] for b, t0 in batch]), device=device)
            fut = torch.as_tensor(np.stack([arrays[b]["ctrl"][t0:t0 + H] for b, t0 in batch]), device=device)
            out = window_unroll(model, scaler, past, fut, len(step), derive, baseline)
            k = torch.as_tensor(np.stack([arrays[b]["k"][t0 - 1:t0 + H] for b, t0 in batch]), device=device)
            if baseline is not None:  # the model's first target is k - k_phys
                out, kphys = out
                k = k - kphys
            mask = torch.as_tensor(np.stack([np.arange(t0 - 1, t0 + H) >= arrays[b]["own"] for b, t0 in batch]),
                                   dtype=torch.float32, device=device)
            z = ((k - float(scaler.target_mean[0])) / float(scaler.target_std[0])).float()
            return (((out[..., 0] - z) ** 2) * mask).sum() / mask.sum().clamp(min=1)

        def validation_score():
            e = rollout_errors(model, scaler, val_s, ctrl, obs, len(step), H, args.stride, train_mean, derive=derive,
                               baseline=baseline)
            return float(np.mean(np.concatenate([v["model"][H] for v in e.values() if v["model"][H]])))

        optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    # ---- training with per-epoch checkpoints
    path = os.path.join(args.out, "checkpoint.pt")
    digest = hashlib.sha256(json.dumps({k: v for k, v in vars(args).items() if k not in ("device", "out")},
                                       sort_keys=True).encode())
    digest.update(open(os.path.join(args.stage1, "model.pt"), "rb").read())
    fingerprint = digest.hexdigest()
    history, best_score, best_state, first_epoch = [], validation_score(), None, 0
    history.append({"epoch": -1, "validation_score": best_score})  # the stage-1 model
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    print(json.dumps(history[-1]), flush=True)
    if os.path.isfile(path):
        state = torch.load(path, map_location=device, weights_only=False)
        if state["fingerprint"] != fingerprint:
            raise SystemExit(f"{path} was written for other arguments or another stage-1 model; move it away")
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        torch.set_rng_state(state["torch_rng"])
        rng.bit_generator.state = state["np_rng"]
        history, best_score, best_state, first_epoch = (state["history"], state["best_score"], state["best_state"],
                                                        state["epochs_done"])
        print(json.dumps({"resumed_after_epoch": first_epoch - 1}), flush=True)
    for epoch in range(first_epoch, args.epochs):
        model.train()
        parts = []
        for _ in range(args.steps_per_epoch):
            batch = [starts[i] for i in rng.integers(0, len(starts), args.batch_size)]
            r_loss = rollout_loss(batch)
            o_loss = one_step_loss() if args.one_step_weight else torch.zeros((), device=device)
            loss = r_loss + args.one_step_weight * o_loss
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            parts.append((r_loss.item(), o_loss.item()))
        model.eval()
        score = validation_score()
        entry = {"epoch": epoch, "rollout_loss": float(np.mean([p[0] for p in parts])),
                 "one_step_loss": float(np.mean([p[1] for p in parts])), "validation_score": score}
        if score < best_score:
            best_score, entry["best"] = score, True
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append(entry)
        torch.save({"fingerprint": fingerprint, "epochs_done": epoch + 1, "model": model.state_dict(),
                    "optimiser": optimiser.state_dict(), "torch_rng": torch.get_rng_state(),
                    "np_rng": rng.bit_generator.state, "history": history, "best_score": best_score,
                    "best_state": best_state}, path + ".part")
        os.replace(path + ".part", path)
        print(json.dumps(entry), flush=True)
    model.load_state_dict(best_state)
    model.eval()

    # ---- test evaluation and outputs in the stage-1 formats
    horizons = [0, 5, 10] if H >= 10 else [0, H]
    if args.kind == "transformer":
        errors = errors_by_sequence(model, scaler, test_s, obs, ctrl, max(horizons), args.stride,
                                    results1["args"]["chunk"], train_mean, derive=derive, baseline=baseline)
    else:
        errors = rollout_errors(model, scaler, test_s, ctrl, obs, len(step), max(horizons), args.stride, train_mean,
                                derive=derive, baseline=baseline)
    rows_, pooled = summarise(errors, horizons)
    keep = {n: v for n, v in rows_.items() if n != "X_fuel_surge"}
    without = []
    for i in range(len(horizons)):  # a sequence too short for a horizon has no error there (None): leave it out
        have = [v for v in keep.values() if v["model"][i] is not None]
        weight = sum(v["n_starts"] for v in have) or 1
        without.append(sum(v["model"][i] * v["n_starts"] for v in have) / weight)
    with open(os.path.join(args.out, "evaluation_test.json"), "w") as f:
        json.dump({"split": "test", "horizons": horizons, "per_sequence": rows_, "pooled": pooled,
                   "without_X_fuel_surge": without, "train_mean_k": train_mean}, f, indent=1)
    model.cpu()
    torch.save({**saved, "state_dict": model.state_dict()}, os.path.join(args.out, "model.pt"))
    for name in ("pca.pkl", "scalers.pkl"):
        if os.path.isfile(os.path.join(args.stage1, name)):
            shutil.copy(os.path.join(args.stage1, name), os.path.join(args.out, name))
    results = {**results1, "stage2": {"args": vars(args), "lr": lr, "history": history, "best_score": best_score,
                                      "seconds": time.time() - start_time,
                                      "test_rollout_pooled": pooled, "test_without_X_fuel_surge": without}}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"test k MAE pcm at horizons {horizons}: pooled {[round(x) for x in pooled['model']]}, "
          f"without X_fuel_surge {[round(x) for x in without]}", flush=True)


if __name__ == "__main__":
    main()
