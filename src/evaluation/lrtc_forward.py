"""Forward model: physical parameters -> LinReTraCe transport curves.

Reproduces the supervisor's data generation (generate_energyfiles.py + submit.py)
with t1 = t, t2 = alpha * t. Validated against gather_mega_imp.hdf5 to ~6e-8
relative deviation (see /gpfs/data/fs72205/sbayerle/ML/lrtc_validation).

Requires the local LinReTraCe install (env.sh sets compilers, MPI, HDF5, Python tools).
"""

from dataclasses import dataclass
from pathlib import Path
import shlex
import subprocess

import h5py
import numpy as np

LRTC_ENV = Path("/gpfs/data/fs72205/sbayerle/software/LinReTraCe/env.sh")

# Parameter ranges of the training grid (submit.py); used to flag extrapolation.
TRAINING_RANGES = {
    "t": (0.1, 1.0),
    "alpha": (1.0, 2.0),
    "delta": (0.02, 0.7),
    "gamma": (5e-6, 5e-3),
    "eposs": (0.05, 0.95),
    "eweight": (1e-6, 1e-2),
}


@dataclass
class Params:
    t: float
    alpha: float
    delta: float
    gamma: float
    eposs: float
    eweight: float
    accdon: int  # +1 donor, -1 acceptor
    # Optional Fermi-liquid term: Gamma(T) = gamma + gamma_T2 * T^2 [eV, eV/K^2]
    # (PRB 105, 085139, Eq. 49). 0 reproduces the training data (constant Gamma).
    gamma_T2: float = 0.0

    def __post_init__(self):
        # Plain Python numbers: NumPy 2 scalars repr as 'np.float64(...)', which
        # ltb/LinReTraCe cannot parse.
        for name in (*TRAINING_RANGES, "gamma_T2"):
            setattr(self, name, float(getattr(self, name)))
        self.accdon = int(self.accdon)
        if self.gamma_T2 < 0:
            raise ValueError("gamma_T2 must be >= 0.")

    def scattering_coefficients(self):
        """LinReTraCe polynomial 'a b c' = a + b*T + c*T^2; constant Gamma stays a single number."""
        if self.gamma_T2 == 0:
            return f"{self.gamma!r}"
        return f"{self.gamma!r} 0.0 {self.gamma_T2!r}"

    def outside_training_range(self):
        return {
            name: (getattr(self, name), bounds)
            for name, bounds in TRAINING_RANGES.items()
            if not bounds[0] <= getattr(self, name) <= bounds[1]
        }


def tbdata(t, alpha):
    t1, t2 = float(t), float(alpha) * float(t)
    lines = ["begin hopping", "  # rx ry rz orb1 orb2 hopping.real"]
    lines.append(f"   0  0  0     1 1 {-6 * t1 - 0.5!r}")
    for r in ("+1  0  0", "-1  0  0", " 0 +1  0", " 0 -1  0", " 0  0 +1", " 0  0 -1"):
        lines.append(f"  {r}     1 1 {t1!r}")
    lines.append(f"   0  0  0     2 2 {+6 * t2 + 0.5!r}")
    for r in ("+1  0  0", "-1  0  0", " 0 +1  0", " 0 -1  0", " 0  0 +1", " 0  0 -1"):
        lines.append(f"  {r}     2 2 {-t2!r}")
    lines += ["end hopping", "", "begin atoms", "  1 0 0 0", "end atoms", "",
              "begin real_lattice", "  1 0 0", "  0 1 0", "  0 0 1", "end real_lattice", ""]
    return "\n".join(lines)


def config(p: Params, energy_file, output_file):
    # Same flags/structure as submit.py. Values are written with full precision
    # (submit.py's rounding only mattered for its grid values).
    return f"""
[General]
RunMode         =  temp
EnergyFile      =  {energy_file}
OutputFile      =  {output_file}
BFieldMode      =  T
Interband       =  F
Intraband       =  T
Boltzmann       =  T
QuadResponse    =  T
FermiOccupation =  F

Bandgap         = {p.delta!r}


[TempMode]
NImp = 1
NominalDoping = T
[[Scattering]]
TMinimum =  5
TMaximum =  1000
TPoints  =  100
TLogarithmic = T
ScatteringCoefficients     =  {p.scattering_coefficients()}
QuasiParticleCoefficients  =  1
[[Impurities]]
[[[1]]]
Percentage = {int(p.accdon)} {p.eweight!r} {p.eposs!r} 1
"""


def _run(cmd, log, cwd):
    script = f"source {shlex.quote(str(LRTC_ENV))} && {cmd}"
    with open(log, "w") as handle:
        subprocess.run(["bash", "-c", script], cwd=cwd, stdout=handle,
                       stderr=subprocess.STDOUT, check=True)


def compute_curves(p: Params, workdir, name, n_mpi=64, kmesh=100, openmp=32, keep_files=True):
    """Run ltb + LinReTraCe for one parameter set; return the archive-style curves.

    kmesh=100 matches the training data; 60 agrees to <~1e-3 in log10 L11 and ~1 uV/K
    in S (checked for FeS2-like parameters) at ~1/4 of the cost.
    """
    if not 0 < p.eposs < 1:
        raise ValueError("eposs must lie strictly between 0 and 1 (Percentage keyword).")
    if min(p.t, p.alpha, p.delta, p.gamma, p.eweight) <= 0 or p.accdon not in (-1, 1):
        raise ValueError(f"Invalid parameters: {p}")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    energy = f"energy_{name}.hdf5"
    (workdir / f"model_{name}.tbdata").write_text(tbdata(p.t, p.alpha))
    _run(f"ltb model_{name}.tbdata {kmesh} {kmesh} {kmesh} 2.0 --output {energy} --openmp {openmp}",
         workdir / f"ltb_{name}.log", workdir)
    (workdir / f"config_{name}").write_text(config(p, energy, f"output_{name}.hdf5"))
    _run(f"mpirun --oversubscribe -np {n_mpi} linretrace config_{name}",
         workdir / f"linretrace_{name}.log", workdir)
    with h5py.File(workdir / f"output_{name}.hdf5", "r") as h5:
        out = {"T": h5[".quantities/tempAxis"][()], "mu": h5[".quantities/mu"][:].real}
        for kind, src in (("kubo", "intra"), ("boltz", "intraBoltzmann")):
            out[kind] = {
                "L11": h5[f"L11/{src}/sum"][:, 0, 0, 0].real,       # xx
                "L12": h5[f"L12/{src}/sum"][:, 0, 0, 0].real,       # xx
                "L11B": h5[f"L11B/{src}/sum"][:, 0, 1, 0, 2].real,  # yxz
                "L12B": h5[f"L12B/{src}/sum"][:, 0, 1, 0, 2].real,  # yxz
            }
    if not keep_files:
        for f in (energy, f"output_{name}.hdf5"):
            (workdir / f).unlink(missing_ok=True)
    return out


def seebeck(L11, L12, T):
    """LinReTraCe convention (postproc 's-'): S = -L12 / (T * L11)  [V/K]."""
    return -np.asarray(L12) / (np.asarray(T) * np.asarray(L11))
