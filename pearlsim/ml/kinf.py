"""k-infinity lattice feature: a lookup k_inf(fuel share, power per fuel pebble, FIMA) from the infinite-lattice
depletion runs (scripts/kinf/build_lattice.py, read_lattice.py), evaluated from observable quantities.

* fuel share: the fraction of the core's pebbles that are fuel, estimated from the control history as v1 estimates
  it for power per fuel pebble (mean fuel insertion over the last ``residence_steps`` steps);
* power per fuel pebble: ``power_per_fuel_pebble_est`` (controls only);
* FIMA: the measured mean burnup of the pebbles leaving the core, ``avg_FIMA`` (an observable).

The table is put on a regular grid once: per lattice run (one fuel share and power), k_inf against FIMA by a
monotone cubic (PCHIP) through the depletion steps, sampled every ``fima_step``; across fuel share and power the
lookup is linear. Inputs outside the grid are clamped to its edges. The same lookup runs in NumPy (feature columns,
evaluation rollouts) and in PyTorch (differentiable, for training through rollouts), so in a rollout the feature
follows the predicted ``avg_FIMA`` (``KinfDerive``).
"""

import numpy as np

FEATURE = "kinf_lattice"
FUEL_SHARE = "fuel_share_est"


def fuel_share_estimate(frame, residence_steps=10):
    """Fraction of the core's pebbles that are fuel: mean fuel insertion over this and the previous
    residence_steps - 1 steps, the history before the first row taken equal to it (as v1_power_per_fuel_pebble)."""
    fuel = 1.0 - frame["graphite_insertion_fraction"].to_numpy(dtype=float)
    padded = np.concatenate([np.full(residence_steps - 1, fuel[0]), fuel])
    return np.convolve(padded, np.ones(residence_steps) / residence_steps, mode="valid")


class KinfTable:
    def __init__(self, fuel_shares, powers, fimas, k):
        self.axes = [np.asarray(a, dtype=float) for a in (fuel_shares, powers, fimas)]
        self.k = np.asarray(k, dtype=float)
        if self.k.shape != tuple(len(a) for a in self.axes):
            raise ValueError(f"table shape {self.k.shape} does not match the axes")

    @classmethod
    def from_csv(cls, path, fima_step=0.1):
        """From read_lattice.py's table; every (fuel share, power) pair of the grid must be present."""
        import pandas as pd
        from scipy.interpolate import PchipInterpolator

        table = pd.read_csv(path)
        table["fs"] = table["fuel_share"].round(4)
        shares = np.sort(table["fs"].unique())
        powers = np.sort(table["power_per_pebble_W"].unique())
        top = table.groupby(["fs", "power_per_pebble_W"])["fima_percent"].max().min()
        fimas = np.arange(0.0, top + 1e-9, fima_step)
        k = np.empty((len(shares), len(powers), len(fimas)))
        for i, f in enumerate(shares):
            for j, p in enumerate(powers):
                run = table[(table["fs"] == f) & (table["power_per_pebble_W"] == p)].sort_values("fima_percent")
                if run.empty:
                    raise ValueError(f"no lattice run at fuel share {f}, {p} W per pebble")
                k[i, j] = PchipInterpolator(run["fima_percent"].to_numpy(), run["kinf"].to_numpy())(fimas)
        return cls(shares, powers, fimas, k)

    def _weights(self, values, axis, lib):
        """Lower index and weight of the upper neighbour along one axis (clamped to the grid)."""
        grid = self.axes[axis]
        if lib == "numpy":
            v = np.clip(values, grid[0], grid[-1])
            i = np.clip(np.searchsorted(grid, v, side="right") - 1, 0, len(grid) - 2)
            g = grid
        else:
            import torch

            g = torch.as_tensor(grid, dtype=values.dtype, device=values.device)
            v = values.clamp(float(grid[0]), float(grid[-1]))
            i = (torch.searchsorted(g, v.contiguous(), right=True) - 1).clamp(0, len(grid) - 2)
        w = (v - g[i]) / (g[i + 1] - g[i])
        return i, w

    def __call__(self, fuel_share, power, fima):
        """k_inf for arrays of fuel share, power per fuel pebble (W) and FIMA (%), NumPy."""
        return self._lookup(np.asarray(fuel_share, float), np.asarray(power, float), np.asarray(fima, float), "numpy")

    def torch(self, fuel_share, power, fima):
        """The same lookup on tensors (differentiable in all three inputs)."""
        return self._lookup(fuel_share, power, fima, "torch")

    def _lookup(self, a, b, c, lib):
        (i, wi), (j, wj), (m, wm) = (self._weights(v, n, lib) for n, v in enumerate((a, b, c)))
        if lib == "numpy":
            k = self.k
        else:
            import torch

            k = torch.as_tensor(self.k, dtype=a.dtype, device=a.device)
        out = 0.0
        for di, fi in ((0, 1 - wi), (1, wi)):
            for dj, fj in ((0, 1 - wj), (1, wj)):
                for dm, fm in ((0, 1 - wm), (1, wm)):
                    out = out + fi * fj * fm * k[i + di, j + dj, m + dm]
        return out


def add_kinf_inputs(frame, table, power_column="power_per_fuel_pebble_est", fima_column="avg_FIMA"):
    """Add the fuel-share estimate and the k_inf feature (from the measured FIMA) to a sequence frame."""
    frame[FUEL_SHARE] = fuel_share_estimate(frame)
    frame[FEATURE] = table(frame[FUEL_SHARE].to_numpy(), frame[power_column].to_numpy(),
                           frame[fima_column].to_numpy())
    return frame


class KinfDerive:
    """In a rollout: recompute a step's k_inf input from its (predicted) observables and its planned controls.

    ``controls`` and ``observables`` are the column lists of the control and observable parts of a token or row;
    the k_inf column is one of the controls. Called with one step's observables and controls (unscaled; last axis
    the columns), it returns the controls with the k_inf entry replaced; NumPy arrays or tensors.
    """

    def __init__(self, table, controls, observables, power_column="power_per_fuel_pebble_est",
                 fima_column="avg_FIMA"):
        self.table = table
        self.k_index = controls.index(FEATURE)
        self.share_index = controls.index(FUEL_SHARE)
        self.power_index = controls.index(power_column)
        self.fima_index = observables.index(fima_column)

    def __call__(self, observed, controls):
        k = self.table(controls[..., self.share_index], controls[..., self.power_index],
                       observed[..., self.fima_index])
        out = np.array(controls, dtype=np.float32, copy=True)
        out[..., self.k_index] = k
        return out

    def torch(self, observed, controls):
        import torch

        k = self.table.torch(controls[..., self.share_index], controls[..., self.power_index],
                             observed[..., self.fima_index])
        before, after = controls[..., :self.k_index], controls[..., self.k_index + 1:]
        return torch.cat([before, k[..., None].to(controls.dtype), after], dim=-1)
