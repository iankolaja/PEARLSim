"""Physics baseline for k: the forecaster learns k - k_phys instead of k (user, 2026-12-08).

    k_phys = a * k_inf + c * power_fraction - b * rod_worth + d

* k_inf: the lattice feature (``kinf.FEATURE``: fuel loading and burnup);
* rod_worth: the reactivity the rods remove at their current depth (``rod_worth_dk``, 0 out, 0.039 fully in);
* power_fraction: power / 280 MW (the power defect).

Why: round 1 moves power and rods together (rods withdrawn as power rises), so a network fitted to k across states
attributes part of the rods' effect to power; a planner asking "power up, rods still" then gets the wrong sign. The
data do identify both effects in step-to-step changes (2026-12-08 probe: dk = -0.0315 dP - 0.89 d rod_worth). The
coefficients b and c come from that fit (training split, own steps; the changes in fuel insertion and k_inf are also
regressors, to control for them), a and d from a fit of the remainder
k + b rod_worth - c power on k_inf. All four inputs are known for any planned step (k_inf recomputed from the
predicted burnup in rollouts), so k_phys gives every forecast the right first-order response to rods and power.
"""

import numpy as np

NOMINAL_POWER = 280e6
INPUTS = ("kinf_lattice", "power", "rod_worth_dk")  # control columns k_phys reads


class PhysicsBaseline:
    def __init__(self, a, b, c, d, control_columns):
        self.a, self.b, self.c, self.d = float(a), float(b), float(c), float(d)
        self.index = [control_columns.index(name) for name in INPUTS]

    @classmethod
    def fit(cls, sequences, control_columns):
        """Coefficients from the own steps of ``sequences`` (the training split)."""
        changes, levels = [], []
        for seq in sequences:
            f = seq.frame
            p, rod, k = f["power"].to_numpy() / NOMINAL_POWER, f["rod_worth_dk"].to_numpy(), f["keff_eos"].to_numpy()
            fuel = 1 - f["graphite_insertion_fraction"].to_numpy()
            own = np.arange(len(f)) >= max(1, seq.first_own_row)
            kinf = f["kinf_lattice"].to_numpy()
            changes.append(np.c_[np.diff(p), np.diff(rod), np.diff(fuel), np.diff(kinf), np.diff(k)][own[1:]])
            levels.append(np.c_[f["kinf_lattice"].to_numpy(), p, rod, k][own])
        x = np.concatenate(changes)
        coef = np.linalg.lstsq(np.c_[np.ones(len(x)), x[:, :4]], x[:, 4], rcond=None)[0]
        c, b = coef[1], -coef[2]
        y = np.concatenate(levels)
        rest = y[:, 3] - c * y[:, 1] + b * y[:, 2]
        d, a = np.linalg.lstsq(np.c_[np.ones(len(y)), y[:, 0]], rest, rcond=None)[0]
        return cls(a, b, c, d, control_columns)

    def coefficients(self):
        return {"a_kinf": self.a, "b_rod_worth": self.b, "c_power_fraction": self.c, "d": self.d}

    def _value(self, kinf, power, rod):
        return self.a * kinf + self.c * power / NOMINAL_POWER - self.b * rod + self.d

    def __call__(self, controls):
        """k_phys from control rows (..., n_controls), NumPy."""
        controls = np.asarray(controls)
        return self._value(*(controls[..., i] for i in self.index))

    def torch(self, controls):
        return self._value(*(controls[..., i] for i in self.index))

    def frame_values(self, frame):
        return self._value(frame["kinf_lattice"].to_numpy(), frame["power"].to_numpy(), frame["rod_worth_dk"].to_numpy())
