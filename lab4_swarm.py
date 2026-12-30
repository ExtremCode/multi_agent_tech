import argparse
import csv
import os
import time
from dataclasses import dataclass

import numpy as np

from src.qopt.instance import load_instance
from src.qopt.fitness import evaluate, oracle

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
    f_batch: object = None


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
        self._fitness_cache = {} if isinstance(problem, FoldedProblem) else None

    def _eval(self, X):
        self.f_calls += len(X)
        if self._fitness_cache is None:
            return np.fromiter((self.pr.f(x) for x in X), dtype=float, count=len(X))
        values = np.empty(len(X), dtype=float)
        missing = {}
        for i, x in enumerate(X):
            key = tuple(float(v) for v in x)
            if key in self._fitness_cache:
                values[i] = self._fitness_cache[key]
            elif key in missing:
                missing[key].append(i)
            else:
                missing[key] = [i]
        if missing:
            keys = list(missing)
            batch = np.asarray(keys, dtype=float)
            if self.pr.f_batch is None:
                calculated = np.fromiter(
                    (self.pr.f(row) for row in batch), dtype=float, count=len(batch)
                )
            else:
                calculated = np.asarray(self.pr.f_batch(batch), dtype=float)
            for key, value in zip(keys, calculated):
                self._fitness_cache[key] = float(value)
                values[missing[key]] = value
        return values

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
    TAU_MIN, TAU_MAX = 0.05, 100.0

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
            leads = np.stack((alpha, beta, delta))
            C = 2.0 * rng.random((3, self.pop, pr.dim))
            A = 2.0 * a * rng.random((3, self.pop, pr.dim)) - a
            D = np.abs(C * leads[:, None, :] - X[None, :, :])
            Y = leads[:, None, :] - A * D
            X = (Y[0] + Y[1] + Y[2]) / 3.0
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
    G0 = 1.0
    ALPHA_G = 2.0

    def run(self):
        rng = np.random.default_rng(self.seed)
        X = self.init_positions(rng)
        V = np.zeros_like(X)
        F = self._eval(X)
        b = int(np.argmin(F))
        best_x, best_f = X[b].copy(), float(F[b])
        hist = []
        eps = 1e-12
        idx = np.arange(self.pop)
        T = max(1, self.iters - 1)
        for t in range(self.iters):
            G = self.G0 * np.exp(-self.ALPHA_G * t / T)
            fmin, fmax = F.min(), F.max()
            q = (fmax - F) / (fmax - fmin + eps)
            m = q / (q.sum() + eps)
            kbest = max(1, int(round(self.pop - (self.pop - 1) * t / T)))
            kb = np.argsort(F)[:kbest]
            diff = X[None, :, :] - X[:, None, :]
            R2 = np.sum(diff * diff, axis=2) + eps
            rj = rng.random(self.pop)
            coef = G * (m[:, None] * m[None, :]) / R2 * rj[None, :]
            colmask = np.zeros(self.pop, dtype=bool)
            colmask[kb] = True
            coef *= colmask[None, :]
            coef[idx, idx] = 0.0
            acc = (coef[:, :, None] * diff).sum(axis=1) / (m + eps)[:, None]
            V = rng.random(self.pop)[:, None] * V + acc
            Xn = X + V
            Xc = self.clip(Xn)
            V[(Xn != Xc).any(axis=1)] = 0.0
            X = Xc
            F = self._eval(X)
            b = int(np.argmin(F))
            if F[b] < best_f:
                best_f, best_x = float(F[b]), X[b].copy()
            hist.append(best_f)
        return best_x, best_f, hist


def greedy_theta(inst, lam, mu, s):
    N, M, I = inst.n_owners, inst.n_flats, inst.n_inst
    x = np.full(N, -1, dtype=int)
    used = np.zeros(M, dtype=bool)
    n_i = np.zeros(I, dtype=int)
    dead = np.zeros(N, dtype=bool)
    free_count = inst.adm_bool.sum(axis=1).astype(int)
    pen_q = float(inst.penalty_quota)
    mu_eff = mu * float(np.max(inst.V0))
    base_gain = s * inst.V0 - mu_eff * (~inst.adm_bool)
    while True:
        cand = np.flatnonzero((x < 0) & ~dead)
        if cand.size == 0:
            break
        priority = s * inst.weight[cand]
        top = cand[priority == priority.max()]
        i = int(top[np.argmin(free_count[top])])
        over_q = n_i[inst.inst_of[i]] >= inst.quota_flats[inst.inst_of[i]]
        quota_penalty = lam * pen_q if over_q else 0.0
        row_gain = np.where(used, -np.inf, base_gain[i])
        a = int(np.argmax(row_gain))
        gain = float(row_gain[a] - quota_penalty)
        if not np.isfinite(gain) or gain <= 0.0:
            dead[i] = True
            continue
        x[i] = a
        used[a] = True
        free_count -= inst.adm_bool[:, a]
        n_i[inst.inst_of[i]] += 1
    return x


def evaluate_theta(inst, theta):
    x = greedy_theta(inst, theta[0], theta[1], theta[2])
    orc = oracle(x, inst)
    mu_eff = theta[1] * float(np.max(inst.V0))
    f_eff = float(orc["f"]) - mu_eff * int(orc["hard_violations"])
    return x, orc, f_eff


def folded_phi(inst, theta):
    x = greedy_theta(inst, theta[0], theta[1], theta[2])
    assigned = x >= 0
    idx = np.flatnonzero(assigned)
    hard = int(np.count_nonzero(~inst.adm_bool[idx, x[idx]]))
    mu_eff = theta[1] * float(np.max(inst.V0))
    f_eff = float(evaluate(x, inst)) - mu_eff * hard
    return -f_eff


SCAN_GRID = np.logspace(-2.0, 2.0, 25)
THETA_NAMES = ["lambda (квоты)", "mu (допустимость)", "s (статус)"]
SWARMS = (("PSO", PSO), ("ACO", ACO), ("GWO", GWO), ("GSA", GSA))


def calibrate_folded_bounds(inst):
    rows = []
    bounds_log = np.empty((3, 2))
    log_grid = np.log10(SCAN_GRID)
    scan_points = np.zeros((3 * len(SCAN_GRID), 3), dtype=float)
    for k in range(3):
        start = k * len(SCAN_GRID)
        stop = start + len(SCAN_GRID)
        scan_points[start:stop, k] = log_grid
    scan_values = -folded_phi_batch(inst, scan_points).reshape(3, len(SCAN_GRID))
    os.makedirs(RESULTS, exist_ok=True)
    for k, nm in enumerate(THETA_NAMES):
        phis = scan_values[k]
        best = float(phis.max())
        tol = 1e-6 * max(1.0, abs(best))
        plateau = phis >= best - tol
        indices = np.flatnonzero(plateau)
        if indices.size == len(SCAN_GRID):
            lo_log = float(log_grid[0] - 1.0)
            hi_log = float(log_grid[-1] + 1.0)
            note = "плато на всей сетке; область поиска расширена на декаду с обеих сторон"
        else:
            first, last = int(indices[0]), int(indices[-1])
            left = max(0, first - 2)
            right = min(len(SCAN_GRID) - 1, last + 2)
            lo_log = float(log_grid[left])
            hi_log = float(log_grid[right])
            notes = []
            if first == 0:
                lo_log = float(log_grid[0] - 1.0)
                notes.append("плато касается нижнего края; граница расширена на декаду")
            if last == len(SCAN_GRID) - 1:
                hi_log = float(log_grid[-1] + 1.0)
                notes.append("плато касается верхнего края; граница расширена на декаду")
            if not notes:
                notes.append("границы включают область плато и соседние области перехода")
            note = "; ".join(notes)
        bounds_log[k] = (lo_log, hi_log)
        for v, ph in zip(SCAN_GRID, phis):
            rows.append({"coord": nm, "value": float(v), "phi": float(ph),
                         "best": best, "note": note})
    with open(os.path.join(RESULTS, "lab4_folded_scan.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["coord", "value", "phi", "best", "note"])
        w.writeheader()
        w.writerows(rows)
    return bounds_log


def folded_phi_batch(inst, Z):
    Z = np.asarray(Z, dtype=float)
    theta = np.power(10.0, Z)
    B = len(theta)
    N, M, I = inst.n_owners, inst.n_flats, inst.n_inst
    batch_idx = np.arange(B)
    owner_idx = np.arange(N)[None, :]
    x = np.full((B, N), -1, dtype=int)
    used = np.zeros((B, M), dtype=bool)
    n_i = np.zeros((B, I), dtype=int)
    dead = np.zeros((B, N), dtype=bool)
    free_count = np.broadcast_to(inst.adm_bool.sum(axis=1), (B, N)).copy()
    _, weight_rank = np.unique(inst.weight, return_inverse=True)
    weight_rank = len(np.unique(inst.weight)) - 1 - weight_rank
    priority_code = (len(np.unique(inst.weight)) - weight_rank) * (M + 1)
    mu_eff = theta[:, 1] * float(np.max(inst.V0))
    base_gain = (theta[:, 2, None, None] * inst.V0[None, :, :]
                 - mu_eff[:, None, None] * (~inst.adm_bool)[None, :, :])
    for _ in range(N):
        cand = (x < 0) & ~dead
        active = cand.any(axis=1)
        if not active.any():
            break
        has_free = (~used).any(axis=1)
        exhausted = active & ~has_free
        dead[exhausted] = True
        active &= has_free
        if not active.any():
            break
        selection_score = np.where(
            cand, priority_code[None, :] - free_count, -np.inf
        )
        chosen_owner = selection_score.argmax(axis=1)
        row_gain = base_gain[batch_idx, chosen_owner]
        available_gain = np.where(used, -np.inf, row_gain)
        chosen_flat = available_gain.argmax(axis=1)
        best_gain = available_gain[batch_idx, chosen_flat]
        inst_id = inst.inst_of[chosen_owner]
        over_q = n_i[batch_idx, inst_id] >= inst.quota_flats[inst_id]
        gain = best_gain - theta[:, 0] * float(inst.penalty_quota) * over_q
        valid = active & np.isfinite(best_gain) & (gain > 0.0)
        invalid_rows = batch_idx[active & ~valid]
        dead[invalid_rows, chosen_owner[invalid_rows]] = True
        valid_rows = batch_idx[valid]
        if valid_rows.size:
            owners = chosen_owner[valid_rows]
            flats = chosen_flat[valid_rows]
            x[valid_rows, owners] = flats
            used[valid_rows, flats] = True
            free_count[valid_rows] -= inst.adm_bool[:, flats].T
            n_i[valid_rows, inst.inst_of[owners]] += 1
    assigned = x >= 0
    safe_flats = np.maximum(x, 0)
    selected_values = inst.V0[owner_idx, safe_flats]
    score = np.where(assigned, selected_values, 0.0).sum(axis=1)
    selected_areas = np.where(assigned, inst.areas[safe_flats], 0.0)
    spent = np.zeros((B, I), dtype=float)
    batch_matrix = np.broadcast_to(batch_idx[:, None], (B, N))
    institute_matrix = np.broadcast_to(inst.inst_of[None, :], (B, N))
    np.add.at(spent, (batch_matrix, institute_matrix), selected_areas)
    area_over = np.maximum(0.0, spent - inst.quota_area[None, :]).sum(axis=1)
    admissible = inst.adm_bool[owner_idx, safe_flats]
    hard = np.count_nonzero(assigned & ~admissible, axis=1)
    f_eff = score - float(inst.penalty_quota) * area_over - mu_eff * hard
    return -f_eff


def folded_phi_factory(inst):
    def f(z):
        theta = np.power(10.0, np.asarray(z, dtype=float))
        return folded_phi(inst, theta)
    return f


def demo_folded(inst, bounds_log, seeds, iters=300):
    lb, ub = bounds_log[:, 0], bounds_log[:, 1]
    pr = FoldedProblem(3, lb, ub, folded_phi_factory(inst), "folded_log",
                       f_batch=lambda Z: folded_phi_batch(inst, Z))
    out = {}
    for name, cls in SWARMS:
        res = []
        for sd in seeds:
            t0 = time.time()
            bz, bf, _ = cls(pr, pop=30, iters=iters, seed=sd).run()
            dt = time.time() - t0
            z = np.clip(bz, lb, ub)
            th = np.power(10.0, z)
            x, orc, f_eff = evaluate_theta(inst, th)
            res.append({"theta": th, "phi": f_eff, "f": f_eff,
                        "time_s": dt,
                        "hard_violations": int(orc["hard_violations"]),
                        "violations": int(orc["violations"]),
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
    bounds_log = calibrate_folded_bounds(inst)
    bounds = np.power(10.0, bounds_log)
    n_seeds = 3 if args.fast else 5
    folded_iters = 50 if args.fast else 300
    res = demo_folded(
        inst, bounds_log, [args.seed + r for r in range(n_seeds)], folded_iters
    )
    with open(os.path.join(RESULTS, "lab4_folded.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["algo", "seed", "phi", "theta", "bounds",
                                           "f", "hard_violations", "time_s",
                                           "violations", "quota_dev_m2"])
        w.writeheader()
        for algo, rs in res.items():
            for r, rec in enumerate(rs):
                w.writerow({"algo": algo, "seed": args.seed + r,
                            "phi": round(rec["phi"], 6),
                            "theta": np.round(rec["theta"], 4).tolist(),
                            "bounds": np.round(bounds, 4).tolist(),
                            "f": round(rec["f"], 6),
                            "hard_violations": rec["hard_violations"],
                            "time_s": round(rec["time_s"], 2),
                            "violations": rec["violations"],
                            "quota_dev_m2": round(rec["quota_dev_m2"], 2)})
    print(f"{'алгоритм':<8}{'среднее f':>12}{'ст.откл f':>12}{'hard':>10}"
          f"{'время,с':>9}{'нарушений':>18}{'откл. квот, м2':>18}")
    for algo, rs in res.items():
        fs = np.array([r_["f"] for r_ in rs])
        hv = np.array([r_["hard_violations"] for r_ in rs], dtype=float)
        vi = np.array([r_["violations"] for r_ in rs], dtype=float)
        qd = np.array([r_["quota_dev_m2"] for r_ in rs])
        tm = float(np.mean([r_["time_s"] for r_ in rs]))
        sfd = fs.std(ddof=1) if len(fs) > 1 else 0.0
        shv = hv.std(ddof=1) if len(hv) > 1 else 0.0
        svi = vi.std(ddof=1) if len(vi) > 1 else 0.0
        sqd = qd.std(ddof=1) if len(qd) > 1 else 0.0
        print(f"{algo:<8}{fs.mean():>12.2f}{sfd:>12.2f}"
              f"{hv.mean():>6.2f}±{shv:>3.2f}{tm:>9.2f}"
              f"{vi.mean():>13.2f}±{svi:>4.2f}"
              f"{qd.mean():>13.2f}±{sqd:>4.2f}")
    all_rec = [(algo, rec) for algo, rs in res.items() for rec in rs]
    best = max(all_rec, key=lambda p: p[1]["f"])
    print(f"лучший: {best[0]} f = {best[1]['f']:.2f}, "
          f"theta* = {np.round(best[1]['theta'], 3).tolist()}, "
          f"hard = {best[1]['hard_violations']}, "
          f"нарушений = {best[1]['violations']}, "
          f"откл. квот = {best[1]['quota_dev_m2']:.2f} м2")


if __name__ == "__main__":
    main()
