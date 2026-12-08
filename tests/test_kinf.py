"""k-infinity lattice decks (scripts/kinf/build_lattice.py): assignment, conditions, rendering."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "kinf"))
import build_lattice as bl  # noqa: E402


def test_assignment_is_nested_and_exact():
    a, b = bl.assign(1000, 0.55, seed=3), bl.assign(1000, 0.25, seed=3)
    assert (a == bl.GRAPHITE_UNIVERSE).sum() == 450 and (b == bl.GRAPHITE_UNIVERSE).sum() == 750
    assert np.all(b[a == bl.GRAPHITE_UNIVERSE] == bl.GRAPHITE_UNIVERSE)  # less fuel contains more fuel's graphite
    assert (bl.assign(1000, 1.0, seed=3) == bl.FUEL_UNIVERSE).all()


def test_conditions_are_those_of_a_core_with_the_same_fuel_share_and_pebble_power():
    from pearlsim import thermal
    nominal = thermal.NOMINAL_POWER / bl.MODEL_PEBBLES
    full, q, x = bl.conditions_for(1.0, nominal, thermal)
    assert q == pytest.approx(1.0) and x == pytest.approx(1.0)
    assert full.kernel == pytest.approx(thermal.T_FUEL_NOMINAL)
    half, q, x = bl.conditions_for(0.5, 2 * nominal, thermal)  # half the fuel at full power: twice the pebble power
    assert q == pytest.approx(2.0) and x == pytest.approx(1.0)
    assert half.salt == pytest.approx(full.salt) and half.kernel > full.kernel


def test_fcc_lattice_has_the_core_packing_and_tiles_without_overlap():
    import math

    from scipy.spatial import cKDTree
    centres, side = bl.lattice_positions(7, bl.CORE_PACKING)
    assert len(centres) == 1372
    assert len(centres) * 4 / 3 * math.pi * 8 / side ** 3 == pytest.approx(bl.CORE_PACKING)
    # the periodic images of the whole cube: no two pebbles closer than a diameter across the faces either
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]) * side
    tiled = (centres[None] + shifts[:, None]).reshape(-1, 3)
    assert cKDTree(tiled).query(centres, k=2)[0][:, 1].min() >= 2 * bl.PEBBLE_RADIUS - 1e-9
    rows = bl.with_copies(centres, np.array(["u"] * len(centres), dtype=object), side)
    for x, y, z, _ in rows:  # every listed sphere reaches into the cube
        assert max(abs(x), abs(y), abs(z)) - bl.PEBBLE_RADIUS < side / 2


def test_copies_take_their_originals_type():
    centres, side = bl.lattice_positions(2, 0.48, arrangement="sc", offset=0.0)
    universes = np.array(["a", "b"] * 4, dtype=object)
    rows = bl.with_copies(centres, universes, side)
    assert len(rows) == 27  # per axis, half the pebbles sit on a face: 8 x 1.5^3 listed spheres
    for x, y, z, u in rows:
        original = int(np.argmin(np.linalg.norm(((np.array([x, y, z]) + side / 2) % side - side / 2)[None]
                                                - ((centres + side / 2) % side - side / 2), axis=1)))
        assert u == universes[original]


def test_deck_renders(tmp_path):
    if not os.path.isdir(os.path.join(bl.WORKSPACE, "frozen", "v2-data")):
        pytest.skip("frozen code not available")
    bl.main([str(tmp_path / "case"), "--fuel-share", "0.55", "--power-per-pebble", "1100"])
    deck = (tmp_path / "case" / "lattice.serpent").read_text()
    assert "set bc 3" in deck and "burn 1 vol" in deck and "thermstoch" in deck and "dep butot" in deck
    assert "mat graphpeb" in deck and "pbed u_lattice u_flibe" in deck and "set inventory all" in deck
    fuel = round(0.55 * 1372)
    assert f"set power {fuel * 1100:.6e}" in deck
    assert f"burn 1 vol {fuel * bl.KERNEL_VOLUME_PER_PEBBLE}" in deck


# ---------------------------------------------------------------- the feature (pearlsim.ml.kinf)

def synthetic_table():
    from pearlsim.ml.kinf import KinfTable
    shares, powers, fimas = np.array([0.12, 0.5, 1.0]), np.array([400.0, 1119.0, 2240.0]), np.linspace(0, 25, 51)
    k = 1.4 - 0.03 * fimas[None, None, :] + 0.2 * shares[:, None, None] - 1e-5 * powers[None, :, None]
    return KinfTable(shares, powers, fimas, k)


def test_lookup_is_exact_on_a_linear_table_and_clamps():
    table = synthetic_table()
    f, p, b = np.array([0.3, 0.12, 1.0]), np.array([700.0, 400.0, 2240.0]), np.array([10.3, 0.0, 25.0])
    assert np.allclose(table(f, p, b), 1.4 - 0.03 * b + 0.2 * f - 1e-5 * p)
    assert np.allclose(table(0.0, 100.0, 40.0), table(0.12, 400.0, 25.0))  # outside the grid: its edge


def test_table_from_lattice_csv(tmp_path):
    import pandas as pd

    from pearlsim.ml.kinf import KinfTable
    rows = [{"fuel_share": f, "power_per_pebble_W": p, "fima_percent": b, "kinf": 1.5 - 0.04 * b + 0.1 * f}
            for f in (0.2, 0.6) for p in (500.0, 1500.0) for b in np.linspace(0, 24.8, 30)]
    pd.DataFrame(rows).to_csv(tmp_path / "t.csv", index=False)
    table = KinfTable.from_csv(tmp_path / "t.csv")
    assert np.allclose(table(0.4, 1000.0, 12.0), 1.5 - 0.48 + 0.04, atol=1e-6)


@pytest.mark.torch
def test_torch_lookup_matches_numpy_and_has_gradients():
    import torch
    table = synthetic_table()
    f, p, b = np.array([0.3, 0.8]), np.array([700.0, 1900.0]), np.array([3.3, 17.0])
    bt = torch.tensor(b, requires_grad=True)
    k = table.torch(torch.tensor(f), torch.tensor(p), bt)
    assert np.allclose(k.detach().numpy(), table(f, p, b))
    k.sum().backward()
    assert np.allclose(bt.grad.numpy(), -0.03)


@pytest.mark.torch
def test_rollouts_recompute_the_feature_from_predicted_burnup():
    """forecaster.rollout (NumPy) and rollout_training.transformer_unroll (torch) give the same steps with the
    feature derived from the predicted observables, and a different result without it."""
    import torch

    from pearlsim.ml.forecaster import TokenScaler, build_model, make_tokens, rollout
    from pearlsim.ml.kinf import FEATURE, FUEL_SHARE, KinfDerive
    from pearlsim.ml.rollout_training import transformer_unroll
    rng = np.random.default_rng(0)
    import pandas as pd

    from pearlsim.ml.data import Sequence
    n = 40
    frame = pd.DataFrame({"avg_FIMA": np.linspace(1, 15, n) + rng.normal(0, 0.1, n), "d2": rng.normal(0, 1, n),
                          "u": rng.uniform(0, 1, n), FUEL_SHARE: rng.uniform(0.2, 1, n),
                          "power_per_fuel_pebble_est": rng.uniform(500, 2000, n), "k": rng.normal(1, 0.1, n)})
    table = synthetic_table()
    frame[FEATURE] = table(frame[FUEL_SHARE], frame["power_per_fuel_pebble_est"], frame["avg_FIMA"])
    obs, ctrl = ["avg_FIMA", "d2"], ["u", FUEL_SHARE, "power_per_fuel_pebble_est", FEATURE]
    tokens = make_tokens([Sequence("s", "s", frame)], obs, ctrl, ["k"])
    scaler = TokenScaler.fit(tokens)
    torch.manual_seed(0)
    model = build_model(6, 2, 1, d_model=16, heads=2, layers=1, max_len=32, dropout=0.0).eval()
    derive = KinfDerive(table, ctrl, obs)
    d, u = frame[obs].to_numpy(np.float32), frame[ctrl].to_numpy(np.float32)
    t0, h = 20, 6
    _, with_feature = rollout(model, scaler, d[t0 - 10:t0], u[t0 - 10:t0], u[t0:t0 + h], with_steps=True, derive=derive)
    _, without = rollout(model, scaler, d[t0 - 10:t0], u[t0 - 10:t0], u[t0:t0 + h], with_steps=True)
    assert not np.allclose(with_feature[1:], without[1:])  # the future feature came from predictions, not the data
    ctx = torch.as_tensor(np.concatenate([d[t0 - 10:t0], u[t0 - 10:t0]], axis=1)[None])
    with torch.no_grad():
        mean, _ = transformer_unroll(model, scaler, ctx, torch.as_tensor(u[None, t0:t0 + h]), 2, derive)
    assert np.allclose(scaler.unscale_z(mean[0].numpy()), with_feature, atol=1e-4)


# ---------------------------------------------------------------- physics baseline (pearlsim.ml.physics_baseline)

def test_physics_baseline_recovers_known_coefficients():
    import pandas as pd

    from pearlsim.ml.data import Sequence
    from pearlsim.ml.physics_baseline import PhysicsBaseline
    rng = np.random.default_rng(0)
    seqs = []
    for s in range(6):
        n = 80
        f = pd.DataFrame({"power": 2.8e8 * np.clip(np.cumsum(rng.normal(0.005, 0.01, n)), 0, 1),
                          "rod_worth_dk": np.clip(0.02 + np.cumsum(rng.normal(0, 0.001, n)), 0, 0.039),
                          "graphite_insertion_fraction": np.linspace(0.8, 0.0, n),
                          "kinf_lattice": 1.3 - 0.003 * np.arange(n) + rng.normal(0, 0.002, n)})
        f["keff_eos"] = 0.8 * f["kinf_lattice"] - 0.03 * f["power"] / 2.8e8 - 0.9 * f["rod_worth_dk"] + 0.15
        seqs.append(Sequence(f"s{s}", f"s{s}", f))
    ctrl = ["power", "graphite_insertion_fraction", "rod_worth_dk", "kinf_lattice"]
    b = PhysicsBaseline.fit(seqs, ctrl)
    assert b.coefficients() == pytest.approx({"a_kinf": 0.8, "b_rod_worth": 0.9, "c_power_fraction": -0.03, "d": 0.15},
                                             abs=2e-3)
    rows = seqs[0].frame[ctrl].to_numpy()
    assert np.allclose(b(rows), seqs[0].frame["keff_eos"], atol=1e-6)
    import torch
    assert np.allclose(b.torch(torch.as_tensor(rows)).numpy(), b(rows))


@pytest.mark.torch
def test_rollouts_add_the_physics_baseline_consistently():
    """forecaster.rollout and transformer_unroll give the same k when the model learns k - k_phys."""
    import pandas as pd
    import torch

    from pearlsim.ml.data import Sequence
    from pearlsim.ml.forecaster import TokenScaler, build_model, make_tokens, rollout
    from pearlsim.ml.kinf import FEATURE, FUEL_SHARE, KinfDerive
    from pearlsim.ml.physics_baseline import PhysicsBaseline
    from pearlsim.ml.rollout_training import transformer_unroll
    rng = np.random.default_rng(1)
    n = 40
    frame = pd.DataFrame({"avg_FIMA": np.linspace(1, 15, n), "d2": rng.normal(0, 1, n),
                          "power": rng.uniform(0.3, 1, n) * 2.8e8, FUEL_SHARE: rng.uniform(0.2, 1, n),
                          "power_per_fuel_pebble_est": rng.uniform(500, 2000, n), "rod_worth_dk": rng.uniform(0, 0.03, n),
                          "k": rng.normal(0, 0.01, n)})
    table = synthetic_table()
    frame[FEATURE] = table(frame[FUEL_SHARE], frame["power_per_fuel_pebble_est"], frame["avg_FIMA"])
    obs, ctrl = ["avg_FIMA", "d2"], ["power", FUEL_SHARE, "power_per_fuel_pebble_est", "rod_worth_dk", FEATURE]
    tokens = make_tokens([Sequence("s", "s", frame)], obs, ctrl, ["k"])
    scaler = TokenScaler.fit(tokens)
    torch.manual_seed(0)
    model = build_model(7, 2, 1, d_model=16, heads=2, layers=1, max_len=32, dropout=0.0).eval()
    derive, base = KinfDerive(table, ctrl, obs), PhysicsBaseline(0.8, 0.9, -0.03, 0.15, ctrl)
    d, u = frame[obs].to_numpy(np.float32), frame[ctrl].to_numpy(np.float32)
    t0, h = 20, 5
    _, k_np = rollout(model, scaler, d[t0 - 10:t0], u[t0 - 10:t0], u[t0:t0 + h], with_steps=True, derive=derive,
                      baseline=base)
    ctx = torch.as_tensor(np.concatenate([d[t0 - 10:t0], u[t0 - 10:t0]], axis=1)[None])
    with torch.no_grad():
        mean, _, kphys = transformer_unroll(model, scaler, ctx, torch.as_tensor(u[None, t0:t0 + h]), 2, derive, base)
    assert np.allclose(scaler.unscale_z(mean[0].numpy())[:, 0] + kphys[0].numpy(), k_np[:, 0], atol=1e-4)
    assert np.isclose(kphys[0, 0].item(), base(u[t0 - 1]), atol=1e-5)  # horizon 0: the last known step's controls
