import argparse
import csv
import os
import time
from dataclasses import dataclass

import numpy as np

from src.qopt.instance import load_instance
from src.qopt.fitness import evaluate, oracle
from src.qopt.greedy import greedy_theta

RESULTS, PLOTS = "results", "plots"


def f_sphere(x):
    return float(np.sum(x * x))


def f_rastrigin(x):
    return float(np.sum(x * x - 10.0 * np.cos(2 * np.pi * x) + 10.0))


def f_rosenbrock(x):
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


assert f_sphere(np.zeros(10)) == 0.0
assert f_rastrigin(np.zeros(10)) == 0.0
assert f_rosenbrock(np.ones(10)) == 0.0


@dataclass
class Problem:
    dim: int
    lb: float
    ub: float
    f: object
    name: str


@dataclass
class FoldedProblem:
    dim: int
    lb: object
    ub: object
    f: object
    name: str
    log_grid: bool = True


PROBLEMS = [
    Problem(10, -5.12, 5.12, f_sphere, "Sphere"),
    Problem(10, -5.12, 5.12, f_rastrigin, "Rastrigin"),
    Problem(10, -5.0, 10.0, f_rosenbrock, "Rosenbrock"),
]


def bounds_of(pr):
    lb = np.broadcast_to(np.asarray(pr.lb, dtype=float), (pr.dim,))
    ub = np.broadcast_to(np.asarray(pr.ub, dtype=float), (pr.dim,))
    return lb, ub


class Swarm:
    def __init__(self, problem, pop=30, iters=10000, seed=42):
        self.pr = problem
        self.pop, self.iters, self.seed = pop, iters, seed
        self._lb, self._ub = bounds_of(problem)
        self.f_calls = 0

    def _eval(self, X):
        self.f_calls += len(X)
        return np.array([self.pr.f(x) for x in X])

    def init_positions(self, rng):
        return rng.uniform(self._lb, self._ub, size=(self.pop, self.pr.dim))

    def clip(self, X):
        return np.clip(X, self._lb, self._ub)

    def run(self):
        raise NotImplementedError


class PSO(Swarm):
    def run(self):
        rng = np.random.default_rng(self.seed)
        pr = self.pr
        X = self.init_positions(rng)
        V = np.zeros_like(X)
        vmax = 0.2 * (self._ub - self._lb)
        F = self._eval(X)
        P, PF = X.copy(), F.copy()
        g = int(np.argmin(PF))
        G, GF = P[g].copy(), float(PF[g])
        hist = []
        T = max(1, self.iters - 1)
        for t in range(self.iters):
            w = 0.9 - (0.9 - 0.4) * t / T
            r1, r2 = rng.random((self.pop, pr.dim)), rng.random((self.pop, pr.dim))
            V = np.clip(w * V + 2.0 * r1 * (P - X) + 2.0 * r2 * (G[None, :] - X),
                        -vmax, vmax)
            X = self.clip(X + V)
            F = self._eval(X)
            imp = F < PF
            P[imp], PF[imp] = X[imp], F[imp]
            g = int(np.argmin(PF))
            if PF[g] < GF:
                G, GF = P[g].copy(), float(PF[g])
            hist.append(GF)
        return G, GF, hist


class ACO(Swarm):
    K = 50
    RHO = 0.1
    TAU_MIN, TAU_MAX = 0.05, 5.0

    def run(self):
        rng = np.random.default_rng(self.seed)
        pr = self.pr
        lb, ub = self._lb, self._ub
        if getattr(pr, "log_grid", False) and np.all(lb > 0):
            levels = np.geomspace(lb, ub, self.K, axis=1)
        else:
            levels = np.linspace(lb, ub, self.K, axis=1)
        cols = np.arange(pr.dim)
        tau = np.full_like(levels, 1.0)
        best_x, best_f = None, np.inf
        hist = []
        dep = (self.TAU_MAX - self.TAU_MIN) * self.RHO
        for t in range(self.iters):
            p = tau / tau.sum(axis=1, keepdims=True)
            u = rng.random((self.pop, pr.dim))
            idx = (u[:, :, None] > np.cumsum(p, axis=1)[None, :, :]).sum(axis=2)
            idx = np.clip(idx, 0, self.K - 1)
            X = levels[cols[None, :], idx]
            F = self._eval(X)
            b = int(np.argmin(F))
            if F[b] < best_f:
                best_f, best_x = float(F[b]), X[b].copy()
            tau *= (1.0 - self.RHO)
            tau[cols, idx[b]] += dep
            np.clip(tau, self.TAU_MIN, self.TAU_MAX, out=tau)
            hist.append(best_f)
        return best_x, best_f, hist


class GWO(Swarm):
    def run(self):
        rng = np.random.default_rng(self.seed)
        pr = self.pr
        X = self.init_positions(rng)
        F = self._eval(X)
        o = np.argsort(F)[:3]
        alpha, beta, delta = X[o[0]].copy(), X[o[1]].copy(), X[o[2]].copy()
        fa, fb, fd = float(F[o[0]]), float(F[o[1]]), float(F[o[2]])
        best_x, best_f = alpha.copy(), fa
        hist = []
        T = max(1, self.iters - 1)
        for t in range(self.iters):
            a = 2.0 - 2.0 * t / T
            leads = (alpha[None, :], beta[None, :], delta[None, :])
            D = [np.abs(c * L - X) for L in leads
                 for c in (2.0 * rng.random((self.pop, pr.dim)),)]
            A = [2.0 * a * rng.random((self.pop, pr.dim)) - a for _ in range(3)]
            X = (leads[0] - A[0] * D[0] + leads[1] - A[1] * D[1]
                 + leads[2] - A[2] * D[2]) / 3.0
            X = self.clip(X)
            F = self._eval(X)
            allF = np.concatenate([F, [fa, fb, fd]])
            allX = np.vstack([X, alpha[None, :], beta[None, :], delta[None, :]])
            o = np.argsort(allF)[:3]
            fa, fb, fd = float(allF[o[0]]), float(allF[o[1]]), float(allF[o[2]])
            alpha, beta, delta = allX[o[0]].copy(), allX[o[1]].copy(), allX[o[2]].copy()
            if fa < best_f:
                best_f, best_x = fa, alpha.copy()
            hist.append(best_f)
        return best_x, best_f, hist


class GSA(Swarm):
    G0 = 70.0
    ALPHA_G = 18.0

    def run(self):
        rng = np.random.default_rng(self.seed)
        pr = self.pr
        X = self.init_positions(rng)
        V = np.zeros_like(X)
        F = self._eval(X)
        b = int(np.argmin(F))
        best_x, best_f = X[b].copy(), float(F[b])
        hist = []
        eps = 1e-12
        span = np.maximum(self._ub - self._lb, eps)
        T = max(1, self.iters - 1)
        for t in range(self.iters):
            G = self.G0 * np.exp(-self.ALPHA_G * t / T)
            fmin, fmax = F.min(), F.max()
            q = (fmax - F) / (fmax - fmin + eps)
            m = q / (q.sum() + eps)
            kbest = max(1, int(round(self.pop - (self.pop - 1) * t / T)))
            kb = np.argsort(F)[:kbest]
            diff = X[kb][None, :, :] - X[:, None, :]
            R = np.sqrt(np.sum(diff * diff / span[None, None, :] ** 2,
                               axis=2)) + eps
            coef = rng.random((self.pop, kbest)) * G * m[kb][None, :] / R
            acc = (coef[:, :, None] * diff).sum(axis=1)
            V = rng.random((self.pop, pr.dim)) * V + acc
            X = self.clip(X + V)
            F = self._eval(X)
            b = int(np.argmin(F))
            if F[b] < best_f:
                best_f, best_x = float(F[b]), X[b].copy()
            hist.append(best_f)
        return best_x, best_f, hist


def folded_phi(inst, theta):
    lam, mu, s = float(theta[0]), float(theta[1]), float(theta[2])
    x = greedy_theta(inst, lam, mu, s)
    return -evaluate(x, inst, penalty_adm=mu)




SCAN_GRID = np.logspace(-1.0, 2.0, 13)
NOMINAL = np.array([1.0, 1.0, 1.0])
THETA_NAMES = ["lambda (квоты)", "mu (допустимость)", "s (статус)"]
SWARMS = (("PSO", PSO), ("ACO", ACO), ("GWO", GWO), ("GSA", GSA))


def calibrate_folded_bounds(inst):
    rows = []
    bounds = np.empty((3, 2))
    for k, nm in enumerate(THETA_NAMES):
        vals, phis = [], []
        for v in SCAN_GRID:
            th = NOMINAL.copy()
            th[k] = float(v)
            vals.append(v)
            phis.append(-folded_phi(inst, th))
        vals, phis = np.array(vals), np.array(phis)
        best = phis.max()
        plateau = phis >= best - 1e-6 * max(1.0, abs(best))
        if plateau.all():
            lo, hi = vals.min(), vals.max()
            note = "phi не зависит от координаты"
        else:
            lo, hi = vals[plateau].min(), vals[plateau].max()
            note = ""
            if lo <= vals.min():
                lo = vals.min() / 10.0
                note = "плато до нижнего края сетки, граница расширена на декаду"
            if hi >= vals.max():
                hi = vals.max() * 10.0
                note = (note + "; " if note else "") \
                    + "плато до верхнего края сетки, граница расширена на декаду"
            if not note and plateau.sum() == 1:
                lo, hi = vals[plateau][0] / 2.0, vals[plateau][0] * 2.0
        if nm.startswith("s"):
            s_ref = min(float(inst.penalty_quota), float(inst.penalty_dup)) \
                / float(np.max(inst.V0))
            note = (note + "; " if note else "") \
                + (f"аналитический ориентир обрыва по s: "
                   f"s* ~ min(pen_q, pen_d)/max(V0) = {s_ref:.2f}")
        bounds[k] = (lo, hi)
        for v, ph in zip(vals, phis):
            rows.append({"coord": nm, "value": v, "phi": ph,
                         "best": best, "note": note})
    with open(os.path.join(RESULTS, "lab4_folded_scan.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["coord", "value", "phi", "best", "note"])
        w.writeheader()
        w.writerows(rows)
    return bounds


def folded_phi_factory(inst):
    def f(theta):
        return folded_phi(inst, theta)
    return f


def demo_folded(inst, bounds, seeds):
    lb, ub = bounds[:, 0], bounds[:, 1]
    pr = FoldedProblem(3, lb, ub, folded_phi_factory(inst), "folded")
    out = {}
    for name, cls in SWARMS:
        res = []
        for sd in seeds:
            t0 = time.time()
            bx, bf, _ = cls(pr, pop=30, iters=300, seed=sd).run()
            dt = time.time() - t0
            th = np.clip(bx, lb, ub)
            x = greedy_theta(inst, th[0], th[1], th[2])
            orc = oracle(x, inst)
            res.append({"theta": th, "phi": -bf, "f": float(orc["f"]),
                        "time_s": dt, "violations": int(orc["violations"]),
                        "quota_dev_m2": float(orc["area_over_m2"])})
        out[name] = res
        print(f"Завершен прогон {name} на сведенной задаче")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="мастер-seed")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    runs = 3 if args.fast else 30
    iters = 800 if args.fast else 10000
    pop = 30

    rows, curves = {}, {}
    for pr in PROBLEMS:
        for name, cls in SWARMS:
            for r in range(runs):
                seed = args.seed + r
                t0 = time.time()
                alg = cls(pr, pop=pop, iters=iters, seed=seed)
                bx, bf, hist = alg.run()
                rows.setdefault((pr.name, name), []).append(
                    {"run": r, "seed": seed, "best_f": bf,
                     "le_1e4": int(bf <= 1e-4), "f_calls": alg.f_calls,
                     "time_s": round(time.time() - t0, 2)})
                curves.setdefault((pr.name, name), []).append(hist)

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)
    cols = ["func", "algo", "run", "seed", "best_f", "le_1e4", "f_calls", "time_s"]
    with open(os.path.join(RESULTS, "lab4_swarm.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for (fn, al), rs in rows.items():
            for r_ in rs:
                w.writerow({"func": fn, "algo": al, **r_})

    print(f"{'функция':<12}{'алгоритм':<8}{'среднее':>12}{'медиана':>12}"
          f"{'ст.откл':>11}{'f<=1e-4':>9}{'вызовы f':>12}{'время':>8}")
    for (fn, al), rs in rows.items():
        fs = np.array([r_["best_f"] for r_ in rs])
        frac = sum(r_["le_1e4"] for r_ in rs) / len(rs)
        t_ = np.mean([r_["time_s"] for r_ in rs])
        fc = np.mean([r_["f_calls"] for r_ in rs])
        print(f"{fn:<12}{al:<8}{fs.mean():>12.3e}{np.median(fs):>12.3e}"
              f"{fs.std(ddof=1):>11.3e}{frac:>9.2f}{fc:>12.0f}{t_:>8.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(PROBLEMS), figsize=(16, 4.5))
        for ax, pr in zip(np.atleast_1d(axes), PROBLEMS):
            for al in ("PSO", "ACO", "GWO", "GSA"):
                hs = np.array(curves[(pr.name, al)])
                for h in hs:
                    ax.plot(h, lw=0.5, alpha=0.15)
                ax.plot(hs.mean(axis=0), lw=2, label=al)
            ax.set_yscale("log")
            ax.set_title(pr.name)
            ax.set_xlabel("итерации, шт.")
            ax.set_ylabel("лучшая f (лог-шкала)")
            ax.legend(fontsize=8)
        fig.suptitle(f"ЛР4: роевые алгоритмы, runs={runs}, iters={iters}, "
                     f"pop={pop}, seed={args.seed}+")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS, "lab4_convergence.png"), dpi=150)
        print("график: plots/lab4_convergence.png")
    except Exception as e:
        print(f"(график не построен: {e})")

    inst = load_instance()
    bounds = calibrate_folded_bounds(inst)
    n_seeds = 3 if args.fast else 5
    res = demo_folded(inst, bounds, [args.seed + r for r in range(n_seeds)])
    with open(os.path.join(RESULTS, "lab4_folded.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["algo", "seed", "phi", "theta", "bounds",
                                           "f", "time_s", "violations",
                                           "quota_dev_m2"])
        w.writeheader()
        for algo, rs in res.items():
            for r, rec in enumerate(rs):
                w.writerow({"algo": algo, "seed": args.seed + r,
                            "phi": round(rec["phi"], 6),
                            "theta": np.round(rec["theta"], 4).tolist(),
                            "bounds": np.round(bounds, 4).tolist(),
                            "f": round(rec["f"], 6),
                            "time_s": round(rec["time_s"], 2),
                            "violations": rec["violations"],
                            "quota_dev_m2": round(rec["quota_dev_m2"], 2)})
    print(f"{'алгоритм':<8}{'среднее f':>12}{'ст.откл f':>12}{'время,с':>9}"
          f"{'нарушений':>18}{'откл. квот, м2':>18}")
    for algo, rs in res.items():
        fs = np.array([r_["f"] for r_ in rs])
        vi = np.array([r_["violations"] for r_ in rs], dtype=float)
        qd = np.array([r_["quota_dev_m2"] for r_ in rs])
        tm = float(np.mean([r_["time_s"] for r_ in rs]))
        sfd = fs.std(ddof=1) if len(fs) > 1 else 0.0
        svi = vi.std(ddof=1) if len(vi) > 1 else 0.0
        sqd = qd.std(ddof=1) if len(qd) > 1 else 0.0
        print(f"{algo:<8}{fs.mean():>12.2f}{sfd:>12.2f}{tm:>9.2f}"
              f"{vi.mean():>13.2f}±{svi:>4.2f}"
              f"{qd.mean():>13.2f}±{sqd:>4.2f}")
    all_rec = [(algo, rec) for algo, rs in res.items() for rec in rs]
    best = max(all_rec, key=lambda p: p[1]["f"])
    print(f"лучший: {best[0]} f = {best[1]['f']:.2f}, "
          f"theta* = {np.round(best[1]['theta'], 3).tolist()}, "
          f"нарушений = {best[1]['violations']}, "
          f"откл. квот = {best[1]['quota_dev_m2']:.2f} м2")


if __name__ == "__main__":
    main()
