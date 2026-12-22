#!/usr/bin/env python
"""Direct LinReTraCe fit of measured L11(T) and S(T), started from the network prediction.

Question answered: can the training model family (2 bands + 1 impurity level + constant
scattering) describe the measurement at all, once parameters may leave the training grid?

Loss = rms(log10 L11_model - log10 L11_meas) / L_SCALE + rms(S_model - S_meas) / S_SCALE
  * L11 on the simulation temperatures inside the measured range (prepared npz).
  * S at the measured temperatures (model interpolated in log T).
  * --free-scale: the L11 term uses the best global factor (mean log offset), i.e. the
    reference-cell mapping is not trusted; S is scale independent anyway.
Optimizer: CMA-ES (cmaes package) in a normalized box, population evaluated in parallel.
Run in the LinReTraCe venv (needs numpy, h5py, cmaes; no torch):
  source .../LinReTraCe/env.sh
  python scripts/fit_experimental_lrtc.py --accdon -1 --tag acc_fixed --minutes 110
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import yaml
from cmaes import CMA

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.evaluation.lrtc_forward import Params, compute_curves, seebeck  # noqa: E402

L_SCALE, S_SCALE = 0.1, 50.0  # 0.1 dex (~26 %) in L11 weighs like 50 uV/K in S
# Search box: (name, low, high, log10?). Much wider than the training grid.
BOX = [("t", 0.02, 3.0, True), ("alpha", 0.5, 4.0, True), ("delta", 0.05, 1.6, False),
       ("gamma", 1e-6, 0.5, True), ("eposs", 0.01, 0.99, False), ("eweight", 1e-8, 0.1, True)]


def to_unit(params):
    u = []
    for name, lo, hi, log in BOX:
        v = params[name]
        u.append((math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) if log else (v - lo) / (hi - lo))
    return np.clip(np.array(u), 0.02, 0.98)


def from_unit(u):
    out = {}
    for (name, lo, hi, log), x in zip(BOX, u):
        x = float(x)
        out[name] = float(10 ** (math.log10(lo) + x * (math.log10(hi) - math.log10(lo))) if log else lo + x * (hi - lo))
    return out


class Objective:
    def __init__(self, prepared, seebeck_file, accdon, free_scale, workdir, kmesh, ranks):
        exp = np.load(prepared, allow_pickle=True)
        self.idx = np.flatnonzero(exp["temp_mask"])
        self.logL = np.log10(exp["L11_ref_on_T_cut"])
        data = np.loadtxt(seebeck_file, comments="#")
        data = data[np.argsort(data[:, 0])]
        self.TS, self.S = data[:, 0], data[:, 1]  # uV/K
        self.accdon, self.free_scale = accdon, free_scale
        self.workdir, self.kmesh, self.ranks = Path(workdir).resolve(), kmesh, ranks
        self._ids = itertools.count(1)  # thread-safe unique evaluation names
        self.counter = 0

    def evaluate(self, params, name=None, kmesh=None, ranks=None):
        number = next(self._ids)
        self.counter = max(self.counter, number)
        name = name or f"e{number:05d}"
        try:
            out = compute_curves(Params(**params, accdon=self.accdon), self.workdir / name, name,
                                 n_mpi=ranks or self.ranks, kmesh=kmesh or self.kmesh, openmp=4, keep_files=False)
            T, L11, L12 = out["T"], out["kubo"]["L11"], out["kubo"]["L12"]
            if not (np.all(np.isfinite(L11)) and np.all(L11[self.idx] > 0) and np.all(np.isfinite(L12))):
                raise ValueError("non-finite or non-positive L11")
            d = np.log10(L11[self.idx]) - self.logL
            offset = d.mean() if self.free_scale else 0.0
            rms_l = float(np.sqrt(np.mean((d - offset) ** 2)))
            S_model = np.interp(np.log(self.TS), np.log(T), seebeck(L11, L12, T) * 1e6)
            rms_s = float(np.sqrt(np.mean((S_model - self.S) ** 2)))
            loss = rms_l / L_SCALE + rms_s / S_SCALE
            result = {"loss": loss, "rms_log10_L11": rms_l, "rms_S_uV": rms_s,
                      "scale_factor": float(10 ** -offset), "curves": out}
        except Exception as error:  # LinReTraCe failure / unphysical region
            failed = self.workdir.parent / "failed_logs" / name
            failed.mkdir(parents=True, exist_ok=True)
            for log in (self.workdir / name).glob("*.log"):
                shutil.copy(log, failed)
            result = {"loss": 1e3, "rms_log10_L11": float("nan"), "rms_S_uV": float("nan"),
                      "scale_factor": float("nan"), "error": str(error)[:200]}
        finally:
            shutil.rmtree(self.workdir / name, ignore_errors=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", type=Path, default=REPO_ROOT / "experimental_data/FeS2_rho_Harada_prepared.npz")
    parser.add_argument("--seebeck", type=Path, default=REPO_ROOT / "experimental_data/FeS2_S_Harada.dat")
    parser.add_argument("--start", type=Path, required=True, help="summary.yaml of predict_experimental.py (network start).")
    parser.add_argument("--accdon", type=int, choices=(-1, 1), required=True)
    parser.add_argument("--free-scale", action="store_true")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "analysis/experimental/fits")
    parser.add_argument("--minutes", type=float, default=110)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--kmesh", type=int, default=60)
    parser.add_argument("--popsize", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.25, help="Initial step in the unit box.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = (args.out_root / args.tag).resolve()
    out.mkdir(parents=True, exist_ok=True)
    objective = Objective(args.prepared, args.seebeck, args.accdon, args.free_scale, out / "work",
                          args.kmesh, args.ranks)
    branch = "donor" if args.accdon > 0 else "acceptor"
    start = {k: float(v) for k, v in yaml.safe_load(args.start.read_text())["predictions"][branch]["params"].items()}
    x0 = to_unit(start)
    optimizer = CMA(mean=x0, sigma=args.sigma, bounds=np.array([[0.0, 1.0]] * len(BOX)),
                    population_size=args.popsize, seed=args.seed)
    log_path = out / "evaluations.csv"
    fields = ["generation", "loss", "rms_log10_L11", "rms_S_uV", "scale_factor"] + [b[0] for b in BOX] + ["error"]
    best = {"loss": float("inf")}
    deadline = time.time() + 60 * args.minutes
    with open(log_path, "w", newline="") as handle, ThreadPoolExecutor(args.workers) as pool:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        # Generation 0: the network prediction itself (reference point).
        first = objective.evaluate(start)
        writer.writerow({"generation": 0, **{k: first.get(k) for k in fields[1:5]}, **start, "error": first.get("error", "")})
        best = {**{k: v for k, v in first.items() if k != "curves"}, "params": start, "generation": 0}
        generation = 0
        while time.time() < deadline and not optimizer.should_stop():
            generation += 1
            xs = [optimizer.ask() for _ in range(optimizer.population_size)]
            params = [from_unit(x) for x in xs]
            results = list(pool.map(objective.evaluate, params))
            optimizer.tell([(x, r["loss"]) for x, r in zip(xs, results)])
            for p, r in zip(params, results):
                writer.writerow({"generation": generation, **{k: r.get(k) for k in fields[1:5]}, **p, "error": r.get("error", "")})
                if r["loss"] < best["loss"]:
                    best = {**{k: v for k, v in r.items() if k != "curves"}, "params": p, "generation": generation}
            handle.flush()
            (out / "best.json").write_text(json.dumps(best, indent=1))
            print(f"gen {generation:3d}: best loss {best['loss']:.3f} (rms log10 L11 {best['rms_log10_L11']:.3f}, "
                  f"rms S {best['rms_S_uV']:.0f} uV/K, scale x{best['scale_factor']:.3g}) "
                  f"sigma {optimizer._sigma:.3f}", flush=True)

    # Confirm the best point on the training-data mesh (100^3).
    final = objective.evaluate(best["params"], name="final_k100", kmesh=100, ranks=32)
    curves = final.pop("curves", None)
    summary = {"tag": args.tag, "accdon": args.accdon, "free_scale": args.free_scale, "start_network": start,
               "network_start_eval": {k: first[k] for k in ("loss", "rms_log10_L11", "rms_S_uV", "scale_factor")},
               "best_search": best, "best_k100": final, "generations": generation,
               "evaluations": objective.counter, "loss_definition": f"rmsL/{L_SCALE} + rmsS/{S_SCALE}"}
    (out / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    if curves is not None:
        np.savez(out / "best_curves_k100.npz", T=curves["T"], L11=curves["kubo"]["L11"], L12=curves["kubo"]["L12"],
                 scale_factor=final["scale_factor"])
    shutil.rmtree(out / "work", ignore_errors=True)
    print(yaml.safe_dump({"best_k100": final, "params": best["params"]}, sort_keys=False))


if __name__ == "__main__":
    main()
