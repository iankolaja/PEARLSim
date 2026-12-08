"""Stage-1 forecaster: next-step prediction of every target, on an experiment config's data and split.

    python scripts/ml/train_forecaster.py OUT_DIR --config experiments/v2_round1.yaml [--device cuda]
        [--epochs 200] [--chunk 128] [--d-model 64] [--layers 3] [--heads 4] [--horizon 10]

Inputs and outputs follow v1 (decision 2026-11-24): one token per step with the step's discharge observables
(the config's ``inputs.dependents``, v2: ``features.OBSERVABLES``) and its controls, plus two inputs derived from the
control history alone, so their future values follow from the planned controls in a rollout: power per fuel pebble
(``features.v1_power_per_fuel_pebble``) and the inserted rod worth (``features.rod_worth_feature``). Targets, trained
together as next-step predictions with one Gaussian NLL (stage 1 of the curriculum):

* the next step's observables (the change D_{i+1} - D_i), the observable head;
* the step's k (``keff_eos``, v1's reactivity target) and the standardised PCA scores of its power and flux meshes
  (``targets.meshes``, PCA fitted on the training families' own rows), the step head.

Model selection: the mean |k error| (pcm) of rollouts ``--horizon`` steps ahead on the validation sequences, from
every ``--stride``-th step, feeding back predicted observables under the true controls (the forecasting task the
model is for). Preemption: the training state is checkpointed every epoch to OUT_DIR/checkpoint.pt and a rerun with
the same arguments resumes from it.

Writes OUT_DIR/results.json (config, split, history, test metrics), model.pt (weights, scaler, columns) and
pca.pkl (mesh PCAs, to reconstruct the meshes from predicted scores).
"""

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import asdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from pearlsim.ml import experiment, features  # noqa: E402
from pearlsim.ml.forecaster import (ForecasterConfig, evaluate, fit, make_tokens, rollout,  # noqa: E402
                                    sliding_outputs)

DERIVED = ["power_per_fuel_pebble_est", "rod_worth_dk"]


def add_derived_controls(sequences):
    """Inputs computed from the control history (full lineage for a branch, see ``ml.data.attach_parents``)."""
    for seq in sequences:
        seq.frame["power_per_fuel_pebble_est"] = features.v1_power_per_fuel_pebble(seq.frame)
        seq.frame["rod_worth_dk"] = features.rod_worth_feature(seq.frame)
    return sequences


def prepare(cfg, max_sequences=None):
    """Sequences, split and columns exactly as a run sees them: derived controls added, mesh PCAs fitted on the
    fit families' own rows and their scores added. Sequences with no own steps (data.context_only) are history for
    their branches only, so they are left out of the split lists (not sampled or scored)."""
    sequences = add_derived_controls(experiment.load_sequences(cfg))
    fit_fams, val_fams, test_fams = experiment.split_families(cfg, sequences)
    pick = lambda fams: [s for s in sequences if s.family in fams and len(s.own_frame())][:max_sequences]  # noqa: E731
    pcas = {prefix: features.MeshPCA(prefix, n).fit([s.own_frame() for s in pick(fit_fams)])
            for prefix, n in cfg["targets"]["meshes"].items()}
    for seq in sequences:
        for pca in pcas.values():
            seq.frame = pca.add_scores(seq.frame)
    ctrl = list(cfg["inputs"]["controls"]) + DERIVED
    derive = None
    if cfg["inputs"].get("kinf_table"):  # k-infinity lattice feature (pearlsim.ml.kinf), recomputed in rollouts
        from pearlsim.ml import kinf

        table = kinf.KinfTable.from_csv(cfg["inputs"]["kinf_table"])
        for seq in sequences:
            kinf.add_kinf_inputs(seq.frame, table)
        ctrl += [kinf.FUEL_SHARE, kinf.FEATURE]
        derive = kinf.KinfDerive(table, ctrl, list(cfg["inputs"]["dependents"]))
    k_target, baseline = "keff_eos", None
    if cfg["targets"].get("physics_baseline"):  # the model learns k - k_phys (pearlsim.ml.physics_baseline)
        from pearlsim.ml.physics_baseline import PhysicsBaseline

        if derive is None:
            raise ValueError("targets.physics_baseline needs inputs.kinf_table")
        baseline = PhysicsBaseline.fit(pick(fit_fams), ctrl)
        for seq in sequences:
            seq.frame["k_phys"] = baseline.frame_values(seq.frame)
            seq.frame["k_residual"] = seq.frame["keff_eos"] - seq.frame["k_phys"]
        k_target = "k_residual"
    return {"fit_fams": fit_fams, "val_fams": val_fams, "test_fams": test_fams, "pcas": pcas,
            "by_split": {"fit": pick(fit_fams), "validation": pick(val_fams), "test": pick(test_fams)},
            "obs": list(cfg["inputs"]["dependents"]), "ctrl": ctrl, "derive": derive, "baseline": baseline,
            "step": [k_target] + [name for pca in pcas.values() for name in pca.names]}


def rollout_k_errors(model, scaler, sequences, obs, ctrl, horizon, stride, context, first=8, derive=None,
                     baseline=None):
    """|k error| in pcm by horizon 0..horizon. A rollout starts at row t0 with rows max(0, t0-context)..t0-1 known;
    horizon h predicts the k of step t0-1+h. Only steps that are the sequence's own count."""
    errors = [[] for _ in range(horizon + 1)]
    for seq in sequences:
        d, u = seq.frame[obs].to_numpy(np.float32), seq.frame[ctrl].to_numpy(np.float32)
        k = seq.frame["keff_eos"].to_numpy()
        for t0 in range(max(first, 1), len(d) - horizon, stride):
            if t0 - 1 + horizon < seq.first_own_row:
                continue
            lo = max(0, t0 - context)
            _, steps = rollout(model, scaler, d[lo:t0], u[lo:t0], u[t0:t0 + horizon], with_steps=True,
                               derive=derive, baseline=baseline)
            for h in range(horizon + 1):
                if t0 - 1 + h >= seq.first_own_row:
                    errors[h].append(1e5 * abs(steps[h, 0] - k[t0 - 1 + h]))
    return [float(np.mean(e)) if e else None for e in errors]


def step_errors(model, scaler, tokens, context, device):
    """Teacher-forced mean |error| per step target over own steps (k in pcm, PCA scores in their std units), each
    step predicted from the ``context`` tokens ending at it."""
    errors = []
    model.eval()
    for b, xs in enumerate(tokens.x):
        positions = np.flatnonzero(tokens.step_own(b))
        if not len(positions):
            continue
        out = sliding_outputs(model, scaler, xs, context, positions, device)
        pred = scaler.unscale_z(out["step_mean"])
        errors.append(np.abs(pred - tokens.z[b][positions]))
    e = np.concatenate(errors).mean(axis=0)
    result = dict(zip(tokens.step_columns, e.tolist(), strict=True))
    result["k_pcm"] = 1e5 * result.pop(tokens.step_columns[0])  # k or k - k_phys: the same error at known steps
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--chunk", type=int, default=128, help="tokens per training chunk = context length")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--k-noise-pcm", type=float, default=None,
                        help="k label-noise floor (default: the data's median keff_eos_unc)")
    parser.add_argument("--max-sequences", type=int, default=None, help="smoke tests: use only the first N per split")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    start = time.time()

    cfg = experiment.load_config(args.config)
    data = prepare(cfg, args.max_sequences)
    fit_fams, val_fams, test_fams, pcas = data["fit_fams"], data["val_fams"], data["test_fams"], data["pcas"]
    obs, ctrl, step = data["obs"], data["ctrl"], data["step"]
    fit_seqs, val_seqs, test_seqs = (data["by_split"][k] for k in ("fit", "validation", "test"))
    train, val, test = (make_tokens(seqs, obs, ctrl, step) for seqs in (fit_seqs, val_seqs, test_seqs))
    print(f"tokens: fit {sum(map(len, train.x))} in {len(train.x)} sequences, validation {sum(map(len, val.x))}, "
          f"test {sum(map(len, test.x))}; {len(obs)} observables, {len(ctrl)} controls, {len(step)} step targets",
          flush=True)

    config = ForecasterConfig(chunk=args.chunk, batch_size=args.batch_size, epochs=args.epochs, lr=args.lr,
                              d_model=args.d_model, heads=args.heads, layers=args.layers, dropout=args.dropout,
                              seed=args.seed, device=args.device, mode="joint", aux_weight=1.0)
    from pearlsim.ml.forecaster import TokenScaler

    scaler = TokenScaler.fit(train)
    y = np.concatenate(train.y)
    noise_var = (features.NoiseModel().sigmas(obs) * np.abs(y).mean(axis=0) / scaler.y_std) ** 2
    k_noise = args.k_noise_pcm or 1e5 * float(np.nanmedian(np.concatenate(
        [s.own_frame()["keff_eos_unc"].to_numpy() for s in fit_seqs])))
    step_noise_var = np.zeros(len(step), np.float32)
    step_noise_var[0] = (k_noise / 1e5 / scaler.z_std[0]) ** 2

    def score(model, sc):
        return rollout_k_errors(model, sc, val_seqs, obs, ctrl, args.horizon, args.stride, args.chunk,
                                derive=data["derive"], baseline=data["baseline"])[-1]

    model, scaler, history = fit(train, config, validation=val, noise_var=noise_var, scaler=scaler,
                                 step_noise_var=step_noise_var, checkpoint=os.path.join(args.out, "checkpoint.pt"),
                                 score=score, log=lambda e: print(json.dumps(e), flush=True))
    results = {
        "config": cfg, "args": vars(args), "forecaster": asdict(config),
        "columns": {"observables": obs, "controls": ctrl, "step": step},
        "physics_baseline": None if data["baseline"] is None else data["baseline"].coefficients(), "k_noise_pcm": k_noise,
        "split": {"fit": fit_fams, "validation": val_fams, "test": test_fams},
        "history": history, "seconds": time.time() - start,
        "test": {"teacher_forced_nll": evaluate(model, scaler, test, config),
                 "teacher_forced_step_mae": step_errors(model, scaler, test, config.chunk, args.device),
                 f"rollout_k_mae_pcm_by_horizon": rollout_k_errors(model, scaler, test_seqs, obs, ctrl,
                                                                   args.horizon, args.stride, args.chunk,
                                                                   derive=data["derive"],
                                                                   baseline=data["baseline"])},
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    import torch

    model.cpu()
    torch.save({"state_dict": model.state_dict(), "scaler": asdict(scaler), "obs": obs, "ctrl": ctrl, "step": step,
                "config": asdict(config)}, os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "pca.pkl"), "wb") as f:
        pickle.dump(pcas, f)
    r = results["test"]["rollout_k_mae_pcm_by_horizon"]
    print("test k MAE pcm by horizon:", [None if v is None else round(v) for v in r], flush=True)


if __name__ == "__main__":
    main()
